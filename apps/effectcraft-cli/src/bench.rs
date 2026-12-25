//! `effectcraft-cli bench --gpu --play N`: N consecutive frames of the active comp on
//! the GPU from `--time`, as playback renders them. Each frame of a movie is a new decoded frame,
//! so each one uploads (16 B/px with plain footage: RGBA f32), unlike `bench --gpu`'s repeats of
//! one frame, which reuse the keyed upload (0 MB up). Per scale (Full, Half): the GPU display path
//! the viewer uses (no readback) with the layer cache, per frame: wall time (median, mean, max) and
//! the uploads / readbacks (MB, and bytes per output pixel). This is the number a later upload
//! format is decided on.

use std::io::Write;
use std::time::Instant;

use effectcraft_engine::Session;
use effectcraft_render::{Backend, LayerCache, RenderOpts, Renderer};
use effectcraft_time::Tick;

use super::{Args, Failure, median};

/// Per frame: MB, and bytes per output pixel, of `bytes` moved over `frames` frames of `px`
/// pixels each.
pub fn per_frame(bytes: u64, frames: usize, px: f64) -> (f64, f64) {
    let b = bytes as f64 / frames.max(1) as f64;
    (b / (1u64 << 20) as f64, b / px.max(1.0))
}

/// The most frames `--play` renders: each one keeps a time (8 bytes).
pub const MAX_PLAY: f64 = 100_000.0;

/// `--play N` as a frame count (at least 1). `inf` or a huge N became usize::MAX, and the
/// timings' `Vec::with_capacity` panicked ("capacity overflow"); a non-number, a non-finite N or
/// one past [`MAX_PLAY`] is a usage error.
pub fn play_frames(args: &Args) -> Result<Option<usize>, Failure> {
    match args.num("--play")? {
        Some(n) if !n.is_finite() || n > MAX_PLAY => Err(Failure::Usage(format!("--play: give a frame count up to {MAX_PLAY} (got {n})"))),
        Some(n) => Ok(Some(n.max(1.0) as usize)),
        None => Ok(None),
    }
}

/// `bench --gpu --play N` (see the module docs).
pub fn gpu_play(s: &Session, args: &Args, n: usize) -> Result<(), Failure> {
    let gpu = effectcraft_gpu::Gpu::try_headless().map_err(|e| Failure::Error(format!("--gpu: no usable GPU adapter ({e})")))?;
    let mut project = (*s.project).clone();
    project.settings.gpu_acceleration = true;
    let project = &project;
    let cid = s.active_comp_id().ok_or_else(|| Failure::Error("no composition".into()))?;
    let comp = project.comp(cid).ok_or_else(|| Failure::Error("no composition".into()))?;
    let name = project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let fr = comp.frame_rate;
    let f0 = fr.frame_at(Tick::from_seconds_f64(args.num("--time")?.unwrap_or(0.0)));
    note!("GPU: {} — {name}: {n} consecutive frames from frame {f0}, each one new (display path, layer cache)", effectcraft_render::Accelerator::name(&gpu));
    note!(
        "{:>5} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9} {:>5}",
        "res",
        "size",
        "median ms",
        "mean ms",
        "max ms",
        "up MB",
        "up B/px",
        "dn MB",
        "dn B/px",
        "cpu"
    );
    for (label, scale) in [("Full", 1.0), ("Half", 0.5)] {
        let cache = LayerCache::default();
        let before = gpu.context().transfer_stats();
        let mut ms = Vec::with_capacity(n);
        let mut on_cpu = 0usize;
        for i in 0..n as i64 {
            let mut r = Renderer::new(project, s.footage.as_ref(), RenderOpts { scale, backend: Backend::Gpu, ..Default::default() });
            r.expr = s.expr.as_deref();
            r.cache = Some(&cache);
            r.accel = Some(&gpu);
            let t0 = Instant::now();
            let frame = gpu.render_display(&r, cid, fr.tick_of(f0 + i));
            gpu.wait();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            on_cpu += usize::from(frame.is_none());
            std::hint::black_box(&frame);
        }
        let after = gpu.context().transfer_stats();
        let (w, h) = ((f64::from(comp.width) * scale).round(), (f64::from(comp.height) * scale).round());
        let (up, up_px) = per_frame(after.upload_bytes.saturating_sub(before.upload_bytes), n, w * h);
        let (dn, dn_px) = per_frame(after.readback_bytes.saturating_sub(before.readback_bytes), n, w * h);
        let mean = ms.iter().sum::<f64>() / n.max(1) as f64;
        let max = ms.iter().copied().fold(0.0, f64::max);
        let med = median(&mut ms);
        note!("{label:>5} {:>10} {med:>10.2} {mean:>10.2} {max:>10.2} {up:>9.2} {up_px:>9.2} {dn:>9.2} {dn_px:>9.2} {on_cpu:>5}", format!("{w}x{h}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_frame_traffic_is_split_over_frames_and_output_pixels() {
        // Ten 1080p frames uploading 16 B/px each.
        let px = 1920.0 * 1080.0;
        let (mb, b_px) = per_frame((16.0 * px) as u64 * 10, 10, px);
        assert!((b_px - 16.0).abs() < 1e-9 && (mb - 16.0 * px / 1048576.0).abs() < 1e-9, "{mb} {b_px}");
        assert_eq!(per_frame(0, 0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn bench_gpu_takes_play() {
        let a = super::super::Args::parse(["bench", "t.ecproj", "--gpu", "--play", "30", "--time", "2"].iter().map(|s| s.to_string()).collect());
        let a = a.unwrap_or_else(|e| panic!("{e}"));
        assert!(a.flag("--gpu"));
        assert_eq!(a.num("--play").ok().flatten(), Some(30.0));
    }

    /// `--play inf` panicked ("capacity overflow", exit 101) and `1e9`
    /// tried to allocate 8 GB: both are usage errors now; a sane count still passes.
    #[test]
    fn bench_play_refuses_nonsense_counts() {
        let play = |n: &str| {
            let a = super::super::Args::parse(["bench", "--gpu", "--play", n].iter().map(|s| s.to_string()).collect()).unwrap_or_else(|e| panic!("{e}"));
            play_frames(&a)
        };
        for bad in ["inf", "-inf", "NaN", "1e30", "1e9", "100001"] {
            assert!(matches!(play(bad), Err(Failure::Usage(m)) if m.starts_with("--play")), "--play {bad} must be a usage error");
        }
        assert!(play("x").is_err(), "not a number");
        for (ok, n) in [("30", 30), ("100000", 100_000), ("0", 1), ("-4", 1)] {
            assert!(matches!(play(ok), Ok(Some(m)) if m == n), "--play {ok}");
        }
    }
}
