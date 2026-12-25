//! The encoders' colour conversion (RGBA → 4:2:0 planes for software H.264, → NV12
//! / P010 for NVENC) runs on the frame workers, so the export thread only encodes
//! (`encode::Convert`, `set_worker_conversion`). The files are byte for byte the ones the
//! encoder's own conversion writes. Without an NVIDIA GPU the NVENC cases fall back to software
//! (noted) and compare that.
//!
//! The bench (`bench_4k_worker_conversion`, ignored) exports a 4K comp of solids alternately both
//! ways: `cargo test -p effectcraft-export --profile gate --test it worker_conversion::bench -- --ignored --nocapture`.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, CodecProfile, OutputFormat, OutputModule, RenderSettings, TimeSpan, VideoEncoder};
use effectcraft_export::{Job, Report, export, set_worker_conversion};
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/worker_conversion").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// `frames` frames of three turned, half-transparent solids over a blue background (every frame
/// the same picture; the rate control still sees a real image).
fn project(w: u32, h: u32, frames: u64, depth: BitDepth) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = depth;
    let mut comp = Comp::new(w, h, FrameRate::new(24, 1), Tick::from_seconds_f64(frames as f64 / 24.0));
    comp.background = [0.1, 0.1, 0.4];
    for (k, (name, color, rot, opacity)) in
        [("Red", [1.0, 0.0, 0.0], -11.0, 100.0), ("Green", [0.1, 0.9, 0.3], 23.0, 60.0), ("Gold", [0.9, 0.7, 0.1], 41.5, 45.0)].into_iter().enumerate()
    {
        let (sw, sh) = (w * (3 + k as u32) / 10, h * (4 + k as u32) / 10);
        let sid = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: sw, height: sh, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, name, LayerSource::Solid { item: sid }, (sw, sh), None);
        for (path, v) in [("transform/rotation", rot), ("transform/opacity", opacity)] {
            if let Some(prop) = l.props.prop_mut(path) {
                prop.value = effectcraft_project::Value::Scalar(v);
            }
        }
        l.in_point = comp.frame_rate.tick_of(k as i64 * 3);
        comp.layers.push(l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn run(p: &Project, cid: ItemId, om: &OutputModule, path: &Path) -> Report {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path: &path_s,
        sink: None,
        options: Default::default(),
        nested_switches: true,
    };
    export(&job, &mut |_| true).expect("export")
}

/// The file `om` writes with the conversion on the workers (`on`) or in the encoder.
fn file(p: &Project, cid: ItemId, om: &OutputModule, dir: &Path, on: bool) -> (Vec<u8>, Report) {
    set_worker_conversion(on);
    let r = run(p, cid, om, &dir.join(if on { "workers.mp4" } else { "encoder.mp4" }));
    set_worker_conversion(true);
    (std::fs::read(&r.path).expect("read output"), r)
}

#[test]
fn worker_conversion_writes_the_same_files() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let module = |format: OutputFormat, encoder: VideoEncoder, profile: CodecProfile| {
        let mut om = OutputModule::for_format(format);
        om.audio = AudioOutput::Off;
        om.encoder = encoder;
        om.codec.profile = profile;
        om
    };
    let cases = [
        ("h264", module(OutputFormat::H264, VideoEncoder::Software, CodecProfile::Main), BitDepth::Bpc8),
        // 318 x 182: chroma rows of an odd width (159).
        ("nvenc-h264", module(OutputFormat::H264, VideoEncoder::Nvenc, CodecProfile::Main), BitDepth::Bpc8),
        // P010 from 16-bit frames.
        ("nvenc-hevc10", module(OutputFormat::Hevc, VideoEncoder::Nvenc, CodecProfile::Main10), BitDepth::Bpc16),
    ];
    for (name, om, depth) in cases {
        let (p, cid) = project(318, 182, 20, depth);
        let dir = out_dir(name);
        let (on, r) = file(&p, cid, &om, &dir, true);
        let (off, _) = file(&p, cid, &om, &dir, false);
        if r.notes.iter().any(|n| n.text.contains("NVENC unavailable")) {
            eprintln!("{name}: NVENC unavailable, compared the software fallback");
        }
        assert!(on.len() > 1000, "{name}: a {}-byte file", on.len());
        assert!(on == off, "{name}: the workers' conversion changed the file ({} vs {} bytes)", on.len(), off.len());
    }
}

/// Export fps of a 4K comp of solids (render cheap, encode dominant), alternately with the
/// conversion on the workers and in the encoder.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn bench_4k_worker_conversion() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = project(3840, 2160, 48, BitDepth::Bpc8);
    let dir = out_dir("bench");
    for encoder in [VideoEncoder::Software, VideoEncoder::Nvenc] {
        let mut om = OutputModule::for_format(OutputFormat::H264);
        om.audio = AudioOutput::Off;
        om.encoder = encoder;
        for pair in 0..3 {
            for on in [false, true] {
                set_worker_conversion(on);
                let t0 = std::time::Instant::now();
                let r = run(&p, cid, &om, &dir.join(format!("{encoder:?}-{pair}-{on}.mp4")));
                let s = t0.elapsed().as_secs_f64();
                let t = r.timings.unwrap_or_default();
                eprintln!(
                    "{encoder:?} pair {pair} workers={on}: {:.2} fps (encode {:.0} %, encoder idle {:.0} %, pixels {:.0} %/thread)",
                    r.frames as f64 / s,
                    t.encode * 100.0 / t.wall.max(1e-9),
                    t.encoder_idle * 100.0 / t.wall.max(1e-9),
                    t.pixels / t.threads.max(1) as f64 * 100.0 / t.wall.max(1e-9)
                );
            }
        }
    }
    set_worker_conversion(true);
}
