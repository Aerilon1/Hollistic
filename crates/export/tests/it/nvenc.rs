//! Output Module ▸ Encoder ▸ NVIDIA NVENC. H.264, HEVC (8 and 10-bit) and AV1 MP4s
//! from the GPU's encoder decode back through Hollistic's own media layer (FilmCraft
//! decoders) and, when installed, ffprobe / ffmpeg. Without an NVIDIA GPU the export falls back
//! to the software encoder and the render log says so (then these tests only check that).
//!
//! The comp: 640×360 @ 24 fps, 2 s (48 frames), dark-blue background, a red solid of 320×360
//! centred from frame 12.

use std::path::{Path, PathBuf};
use std::process::Command;

use effectcraft_color::Label;
use effectcraft_export::render_queue::{
    AudioOutput, CodecProfile, OutputFormat, OutputModule, RateControlMode, RenderLog, RenderSettings, TimeSpan, VideoEncoder,
};
use effectcraft_export::{Job, JobOptions, export};
use effectcraft_media::MediaPool;
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 640;
const H: u32 = 360;
const FRAMES: u64 = 48;
const BG: [f32; 3] = [0.1, 0.1, 0.4];

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/nvenc").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn project(w: u32, h: u32) -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(w, h, FrameRate::new(24, 1), Tick::from_seconds_f64(FRAMES as f64 / 24.0));
    comp.background = BG;
    let sid = p.add_item("Red", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: w / 2, height: h, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Red", LayerSource::Solid { item: sid }, (w / 2, h), None);
    l.in_point = comp.frame_rate.tick_of(12);
    comp.layers.push(l);
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// Export; returns the movie path and the render log's text.
fn run(p: &Project, cid: ItemId, om: &OutputModule, path: &Path) -> (PathBuf, String) {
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
        options: JobOptions { log: RenderLog::PlusSettings, ..Default::default() },
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    let log = r.log.as_deref().map(|l| std::fs::read_to_string(l).unwrap_or_default()).unwrap_or_default();
    (PathBuf::from(r.path), log)
}

fn module(format: OutputFormat) -> OutputModule {
    let mut om = OutputModule::for_format(format);
    om.audio = AudioOutput::Off;
    om.encoder = VideoEncoder::Nvenc;
    om.bitrate_kbps = 4000;
    om
}

fn near(a: [f32; 4], b: [f32; 3], tol: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

/// Decode every frame through FilmCraft and check the corner (background) and the centre.
fn check(path: &Path) {
    let f = effectcraft_media::probe(path).expect("probe our output");
    assert_eq!((f.width, f.height), (W, H));
    let n = f.frame_rate.frame_at(f.duration - Tick(1)) + 1;
    assert_eq!(n as u64, FRAMES, "frame count from duration");
    let pool = MediaPool::new();
    for k in 0..FRAMES {
        let img = pool.frame_at(&f, f.frame_rate.tick_of(k as i64)).expect("decode");
        let corner = img.data[img.idx(4, 4)];
        assert!(near(corner, BG, 0.06), "{}: frame {k} corner {corner:?}", path.display());
        let c = img.data[img.idx(img.width / 2, img.height / 2)];
        let want = if k >= 12 { [1.0, 0.0, 0.0] } else { BG };
        assert!(near(c, want, 0.08), "{}: frame {k} centre {c:?} want {want:?}", path.display());
    }
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// ffprobe: `codec|w|h|pix_fmt|frames`; ffmpeg decodes every frame without a message.
fn oracle(path: &Path, want: &str) {
    if !have("ffprobe") || !have("ffmpeg") {
        eprintln!("ffprobe / ffmpeg not found: skipping the oracle");
        return;
    }
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=codec_name,width,height,pix_fmt,nb_read_frames"])
        .args(["-of", "compact=p=0:nk=1"])
        .arg(path)
        .output()
        .expect("ffprobe");
    assert!(out.status.success() && out.stderr.is_empty(), "ffprobe rejected {}: {}", path.display(), String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), want, "{}", path.display());
    let st = Command::new("ffmpeg").args(["-hide_banner", "-v", "error", "-i"]).arg(path).args(["-f", "null", "-"]).output().expect("ffmpeg");
    assert!(st.status.success() && st.stderr.is_empty(), "ffmpeg decode of {}: {}", path.display(), String::from_utf8_lossy(&st.stderr));
}

/// Whether the export really used NVENC (otherwise this machine has no NVIDIA GPU).
fn used_nvenc(log: &str) -> bool {
    if log.contains("NVENC unavailable") {
        eprintln!("skipping: {}", log.lines().find(|l| l.contains("NVENC unavailable")).unwrap_or_default());
        return false;
    }
    assert!(log.contains("Encoder: NVIDIA NVENC (GPU)"), "render log lists the encoder:\n{log}");
    true
}

/// The line the first encoder open logs names the card and its PCI bus id with a GPU
/// (and says why there is none without one); either way it is one line starting with the role.
#[cfg(windows)]
#[test]
fn the_nvenc_card_line_names_the_card() {
    let line = effectcraft_nvcodec::describe_card("NVENC");
    assert!(line.starts_with("NVENC card: ") && !line.contains('\n'), "{line}");
    if effectcraft_nvcodec::encoder_available().is_ok() {
        let name = effectcraft_nvcodec::gpu_name().unwrap_or_default();
        assert!(line.contains(&name) && line.contains("(PCI "), "{line}");
    } else {
        assert!(line.contains("none (") || line.contains("(PCI "), "{line}");
    }
    eprintln!("{line}");
}

#[test]
fn nvenc_h264_mp4() {
    let dir = out_dir("h264");
    let (p, cid) = project(W, H);
    let (path, log) = run(&p, cid, &module(OutputFormat::H264), &dir.join("out.mp4"));
    if used_nvenc(&log) {
        check(&path);
        oracle(&path, &format!("h264|{W}|{H}|yuv420p|{FRAMES}"));
    }
}

#[test]
fn nvenc_hevc_mp4_8_and_10_bit() {
    let dir = out_dir("hevc");
    let (p, cid) = project(W, H);
    for (profile, pix) in [(CodecProfile::Main, "yuv420p"), (CodecProfile::Main10, "yuv420p10le")] {
        let mut om = module(OutputFormat::Hevc);
        om.codec.profile = profile;
        om.codec.rate_control = RateControlMode::Quality;
        om.codec.quality = 80;
        let (path, log) = run(&p, cid, &om, &dir.join(format!("{profile:?}.mp4")));
        if used_nvenc(&log) {
            check(&path);
            oracle(&path, &format!("hevc|{W}|{H}|{pix}|{FRAMES}"));
        }
    }
}

#[test]
fn nvenc_av1_mp4() {
    let dir = out_dir("av1");
    let (p, cid) = project(W, H);
    for (profile, pix) in [(CodecProfile::Main, "yuv420p"), (CodecProfile::Main10, "yuv420p10le")] {
        let mut om = module(OutputFormat::Av1);
        om.codec.profile = profile;
        let (path, log) = run(&p, cid, &om, &dir.join(format!("{profile:?}.mp4")));
        if used_nvenc(&log) {
            check(&path);
            oracle(&path, &format!("av1|{W}|{H}|{pix}|{FRAMES}"));
        }
    }
}

#[test]
fn nvenc_falls_back_to_software_with_a_note() {
    // NVENC needs even sizes: an odd-sized AV1 movie still exports, in software.
    let dir = out_dir("fallback");
    let (p, cid) = project(33, 25);
    let (path, log) = run(&p, cid, &module(OutputFormat::Av1), &dir.join("odd.mp4"));
    assert!(log.contains("NVENC unavailable"), "render log notes the fallback:\n{log}");
    let f = effectcraft_media::probe(&path).expect("probe the software output");
    assert_eq!((f.width, f.height), (33, 25));
}

/// Output Module ▸ Encoder ▸ Automatic where NVENC can't open (forced off here,
/// no GPU needed): the software encoder writes the movie and the render log says what Automatic chose.
#[test]
fn automatic_falls_back_to_software_and_says_so() {
    let dir = out_dir("auto_fallback");
    let (p, cid) = project(W, H);
    let om = OutputModule { encoder: VideoEncoder::Auto, ..module(OutputFormat::H264) };
    effectcraft_export::force_nvenc_unavailable(true);
    let (path, log) = run(&p, cid, &om, &dir.join("auto.mp4"));
    effectcraft_export::force_nvenc_unavailable(false);
    assert!(log.contains("Encoder: Automatic -> software: NVENC unavailable (turned off for this test); used the software encoder"), "{log}");
    assert!(!log.contains("Automatic -> NVENC"), "{log}");
    check(&path);
}

/// Automatic on this machine: NVENC with an NVIDIA GPU, software without one; the
/// render log names the one it used, and the movie decodes either way.
#[test]
fn automatic_says_what_it_chose() {
    let dir = out_dir("auto");
    let (p, cid) = project(W, H);
    let om = OutputModule { encoder: VideoEncoder::Auto, ..module(OutputFormat::H264) };
    let (path, log) = run(&p, cid, &om, &dir.join("auto.mp4"));
    let nvenc = log.contains("Encoder: Automatic -> NVENC");
    assert!(nvenc != log.contains("Encoder: Automatic -> software: "), "exactly one choice in the log:\n{log}");
    eprintln!("Automatic chose {}", if nvenc { "NVENC" } else { "software" });
    check(&path);
}

/// A Render Queue item with two Automatic modules (H.264 and HEVC) shares
/// one render (`export_many`, each module encodes on its own thread): each module chooses its
/// encoder itself, says so in its notes, and writes a movie that decodes.
#[test]
fn automatic_two_modules_share_a_render() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner()); // Sharing needs the overlapped pipeline
    let dir = out_dir("auto_two_modules");
    let (p, cid) = project(W, H);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let oms = [OutputFormat::H264, OutputFormat::Hevc].map(|f| OutputModule { encoder: VideoEncoder::Auto, ..module(f) });
    let paths = ["a.mp4", "b.mp4"].map(|n| dir.join(n).to_string_lossy().to_string());
    let jobs: Vec<Job> = oms
        .iter()
        .zip(&paths)
        .map(|(om, path)| Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &s,
            output: om,
            path,
            sink: None,
            options: JobOptions::default(),
            nested_switches: true,
        })
        .collect();
    assert_eq!(effectcraft_export::share_blocker(&jobs), None, "two movie modules of one item share the render");
    for (r, path) in effectcraft_export::export_many(&jobs, &mut |_| true).into_iter().zip(&paths) {
        let r = r.expect("module export");
        let chose: Vec<&str> = r.notes.iter().map(|n| n.text.as_str()).filter(|t| t.starts_with("Encoder: Automatic -> ")).collect();
        assert_eq!(chose.len(), 1, "{path}: one choice in the module's notes: {:?}", r.notes);
        assert!(!r.notes.iter().any(|n| n.warning), "{path}: Automatic warns about nothing: {:?}", r.notes);
        eprintln!("{path}: {}", chose[0]);
        check(Path::new(path));
    }
}

/// The note Automatic's restart leaves after the forced failure at frame 10.
const RESTART_NOTE: &str =
    "Encoder: Automatic -> software: NVENC unavailable (failed mid-export: NVENC: failed at frame 10 (forced for this test)); used the software encoder";

/// Automatic, and NVENC fails at frame 10 of 48 (as `CUDA_ERROR_ILLEGAL_ADDRESS` did
/// on the CPU render path): the movie restarts on the software encoder, every frame is there, and
/// the render log says why. No GPU needed (the switch fails whichever encoder Automatic chose).
#[test]
fn automatic_restarts_in_software_when_nvenc_fails_mid_export() {
    let dir = out_dir("auto_mid_failure");
    let (p, cid) = project(W, H);
    for format in [OutputFormat::H264, OutputFormat::Hevc] {
        let om = OutputModule { encoder: VideoEncoder::Auto, ..module(format) };
        effectcraft_export::force_nvenc_failure_after(Some(10));
        let (path, log) = run(&p, cid, &om, &dir.join(format!("{format:?}.mp4")));
        effectcraft_export::force_nvenc_failure_after(None);
        assert!(log.contains(RESTART_NOTE), "{format:?}: the render log says why:\n{log}");
        assert!(log.contains("Result: Done (48 frames"), "{format:?}:\n{log}");
        check(&path);
    }
}

/// A volume that is full only while the first attempt's partial movie is on it.
struct FullWhilePartial(String);

impl effectcraft_project::render_queue::StorageQuota for FullWhilePartial {
    fn has_room(&self, path: &str, _: u64) -> bool {
        path != self.0 || !Path::new(path).exists()
    }
}

/// Automatic's software restart with Storage Overflow on: the failed NVENC
/// attempt's partial movie is removed before the restart places the movie, so it lands at the
/// output path (no overflow folder, nothing corrupt left behind); alone and as a module of a
/// shared render. Before, the partial file counted against the volume and stayed there.
#[test]
fn automatic_restart_removes_the_partial_movie_before_placing_it_again() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner()); // Another test's `set_render_overlap(false)` made `can_share` say no
    let dir = out_dir("auto_mid_failure_overflow");
    let over = dir.join("overflow");
    std::fs::create_dir_all(&over).expect("mkdir");
    let (p, cid) = project(W, H);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    assert!(s.storage_overflow);
    let oms = [OutputFormat::H264, OutputFormat::Hevc].map(|f| OutputModule { encoder: VideoEncoder::Auto, ..module(f) });
    let paths = ["a.mp4", "b.mp4"].map(|n| dir.join(n).to_string_lossy().to_string());
    let quotas = paths.clone().map(FullWhilePartial);
    let jobs: Vec<Job> = oms
        .iter()
        .zip(&paths)
        .zip(&quotas)
        .map(|((om, path), q)| Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &s,
            output: om,
            path,
            sink: None,
            options: JobOptions { storage: Some(q), overflow: vec![over.to_string_lossy().to_string()], ..Default::default() },
            nested_switches: true,
        })
        .collect();
    let landed = |r: effectcraft_export::Report, path: &str| {
        assert!(r.notes.iter().any(|n| n.text == RESTART_NOTE), "{path}: {:?}", r.notes);
        assert_eq!(r.path, path, "the restarted movie is at the output path");
        assert!(r.overflow.is_empty(), "nothing overflowed: {:?}", r.overflow);
        check(Path::new(path));
    };
    // Alone.
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let r = export(&jobs[0], &mut |_| true);
    effectcraft_export::force_nvenc_failure_after(None);
    landed(r.expect("export"), &paths[0]);
    assert_eq!(std::fs::read_dir(&over).expect("overflow dir").count(), 0, "the overflow folder stays empty");
    std::fs::remove_file(&paths[0]).expect("rm");
    // Two modules of a shared render.
    assert_eq!(effectcraft_export::share_blocker(&jobs), None, "the modules share the render");
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let rs = effectcraft_export::export_many(&jobs, &mut |_| true);
    effectcraft_export::force_nvenc_failure_after(None);
    for (r, path) in rs.into_iter().zip(&paths) {
        landed(r.expect("module export"), path);
    }
    assert_eq!(std::fs::read_dir(&over).expect("overflow dir").count(), 0, "the overflow folder stays empty");
}

/// An explicit Output Module ▸ Encoder ▸ NVIDIA NVENC keeps reporting the failure.
#[test]
fn an_explicit_nvenc_choice_reports_a_mid_export_failure() {
    let dir = out_dir("nvenc_mid_failure");
    let (p, cid) = project(W, H);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = module(OutputFormat::H264);
    let path = dir.join("nvenc.mp4").to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path,
        sink: None,
        options: JobOptions::default(),
        nested_switches: true,
    };
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let r = export(&job, &mut |_| true);
    effectcraft_export::force_nvenc_failure_after(None);
    let e = r.expect_err("the failure is reported").to_string();
    assert!(e.contains("NVENC: failed at frame 10"), "{e}");
}

/// Two Automatic modules sharing one render, NVENC failing in both: each module
/// leaves the shared feed, exports again on its own in software, says why and writes every frame.
#[test]
fn automatic_modules_of_a_shared_render_restart_in_software() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = out_dir("auto_mid_failure_two_modules");
    let (p, cid) = project(W, H);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let oms = [OutputFormat::H264, OutputFormat::Hevc].map(|f| OutputModule { encoder: VideoEncoder::Auto, ..module(f) });
    let paths = ["a.mp4", "b.mp4"].map(|n| dir.join(n).to_string_lossy().to_string());
    let jobs: Vec<Job> = oms
        .iter()
        .zip(&paths)
        .map(|(om, path)| Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &s,
            output: om,
            path,
            sink: None,
            options: JobOptions::default(),
            nested_switches: true,
        })
        .collect();
    assert_eq!(effectcraft_export::share_blocker(&jobs), None, "the modules share the render");
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let rs = effectcraft_export::export_many(&jobs, &mut |_| true);
    effectcraft_export::force_nvenc_failure_after(None);
    for (r, path) in rs.into_iter().zip(&paths) {
        let r = r.expect("module export");
        assert!(r.notes.iter().any(|n| n.text == RESTART_NOTE), "{path}: {:?}", r.notes);
        check(Path::new(path));
    }
}

/// The bytes of 1080p NVENC exports (H.264, HEVC Main 10, AV1 10-bit) of a comp with
/// soft edges in several colours, and the time they took. The NV12 / P010 preparation must not
/// change them: `cargo test --release -p effectcraft-export --test nvenc nvenc_output_bytes -- --ignored --nocapture`
/// prints a hash per file to compare across builds.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn nvenc_output_bytes() {
    use std::hash::{Hash, Hasher};
    let (w, h) = (1920, 1080);
    let mut p = Project::default();
    let mut comp = Comp::new(w, h, FrameRate::new(24, 1), Tick::from_seconds_f64(FRAMES as f64 / 24.0));
    comp.background = BG;
    for (k, (name, color, rot, opacity)) in
        [("Red", [1.0, 0.0, 0.0], -11.0, 100.0), ("Green", [0.1, 0.9, 0.3], 23.0, 60.0), ("Gold", [0.9, 0.7, 0.1], 41.5, 45.0)].into_iter().enumerate()
    {
        let (sw, sh) = (700 + 130 * k as u32, 500 + 70 * k as u32);
        let sid = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: sw, height: sh, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, name, LayerSource::Solid { item: sid }, (sw, sh), None);
        for (path, v) in [("transform/rotation", rot), ("transform/opacity", opacity)] {
            if let Some(prop) = l.props.prop_mut(path) {
                prop.value = effectcraft_project::Value::Scalar(v);
            }
        }
        comp.layers.push(l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let dir = out_dir("bytes");
    for (format, profile) in [
        (OutputFormat::H264, CodecProfile::Main),
        (OutputFormat::Hevc, CodecProfile::Main10),
        (OutputFormat::Av1, CodecProfile::Main10),
        (OutputFormat::Hevc, CodecProfile::Main),
    ] {
        let mut om = module(format);
        om.codec.profile = profile;
        let path = dir.join(format!("{format:?}.mp4"));
        let t0 = std::time::Instant::now();
        let (path, log) = run(&p, cid, &om, &path);
        let took = t0.elapsed();
        if !used_nvenc(&log) {
            return;
        }
        let bytes = std::fs::read(&path).expect("read");
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hs);
        eprintln!("{format:?} {profile:?}: {} bytes, hash {:016x}, {:?} ({:?} per frame)", bytes.len(), hs.finish(), took, took / FRAMES as u32);
    }
}

/// What the Automatic default costs and saves: a 1080p and a 4K H.264 export (2 s,
/// rotated soft-edged solids over a gradient, the module's Auto bitrate), Software vs Automatic,
/// time and file size printed. GPU: `cargo test -p effectcraft-export --profile gate --test it
/// nvenc::automatic_vs_software_time_and_size -- --ignored --nocapture`.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn automatic_vs_software_time_and_size() {
    for (w, h) in [(1920u32, 1080u32), (3840, 2160)] {
        let mut p = Project::default();
        let mut comp = Comp::new(w, h, FrameRate::new(24, 1), Tick::from_seconds_f64(FRAMES as f64 / 24.0));
        comp.background = BG;
        let gid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5; 3], width: w, height: h, pixel_aspect: 1.0 }));
        let mut g = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: gid }, (w, h), None);
        let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
        let mut next = p.next_id;
        let fx = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, [w as f64, h as f64]);
        p.next_id = next;
        g.props.sub_mut("effects").expect("effects").children.push(fx.into());
        for (k, (name, color, rot)) in [("Red", [1.0, 0.0, 0.0], -11.0), ("Green", [0.1, 0.9, 0.3], 23.0)].into_iter().enumerate() {
            let (sw, sh) = (w / 3 + 130 * k as u32, h / 2);
            let sid = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: sw, height: sh, pixel_aspect: 1.0 }));
            let mut l = build::layer(&mut p, &comp, name, LayerSource::Solid { item: sid }, (sw, sh), None);
            l.props.prop_mut("transform/rotation").expect("rotation").keys = vec![
                effectcraft_project::Keyframe::new(Tick::ZERO, effectcraft_project::Value::Scalar(rot)),
                effectcraft_project::Keyframe::new(comp.duration, effectcraft_project::Value::Scalar(rot + 90.0)),
            ];
            comp.layers.push(l);
        }
        comp.layers.push(g);
        let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let dir = out_dir(&format!("auto-vs-software-{h}p"));
        for encoder in [VideoEncoder::Software, VideoEncoder::Auto, VideoEncoder::Software, VideoEncoder::Auto] {
            let om = OutputModule { encoder, audio: AudioOutput::Off, ..OutputModule::for_format(OutputFormat::H264) };
            let t0 = std::time::Instant::now();
            let (path, log) = run(&p, cid, &om, &dir.join(format!("{encoder:?}.mp4")));
            let took = t0.elapsed();
            let chose = if log.contains("Automatic -> NVENC") { "NVENC" } else { "software" };
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            eprintln!("{w}x{h} {encoder:?} ({chose}): {took:?}, {bytes} bytes");
        }
    }
    #[cfg(windows)]
    eprintln!("{}", effectcraft_nvcodec::describe_card("NVENC"));
}

/// NVENC HEVC Main10 of a 16 bpc gradient (black at the top to white at the
/// bottom, one 10-bit step per row) keeps more than 256 luma levels: P010 is made from 16-bit
/// frames, not from 8-bit ones × 4. Row means (64 pixels each, rounded to 1/1023) are counted,
/// so codec noise adds no levels: an 8-bit stage leaves about 220. Without an NVIDIA GPU the
/// software Main10 fallback is checked instead (it keeps 10 bits too).
#[test]
fn nvenc_hevc_main10_keeps_ten_bit_levels() {
    let (w, h) = (256u32, 1024u32);
    let mut p = Project::default();
    p.settings.bit_depth = effectcraft_project::BitDepth::Bpc16;
    let mut comp = Comp::new(w, h, FrameRate::new(24, 1), Tick::from_seconds_f64(3.0 / 24.0));
    comp.background = [0.0; 3];
    let sid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5; 3], width: w, height: h, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: sid }, (w, h), None);
    let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, [w as f64, h as f64]);
    p.next_id = next;
    l.props.sub_mut("effects").expect("effects").children.push(g.into());
    comp.layers.push(l);
    let cid = p.add_item("Ramp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let mut om = module(OutputFormat::Hevc);
    om.codec.profile = CodecProfile::Main10;
    om.codec.rate_control = RateControlMode::Quality;
    om.codec.quality = 100;
    let dir = out_dir("main10-levels");
    let (path, log) = run(&p, cid, &om, &dir.join("ramp.mp4"));
    let what = if used_nvenc(&log) { "NVENC" } else { "software fallback" };
    let f = effectcraft_media::probe(&path).expect("probe our output");
    let img = MediaPool::new().frame_at(&f, f.frame_rate.tick_of(1)).expect("decode");
    let mut levels = std::collections::BTreeSet::new();
    for y in 0..img.height {
        let sum: f32 = (0..img.width)
            .map(|x| {
                let q = img.data[img.idx(x, y)];
                0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2]
            })
            .sum();
        levels.insert((sum / img.width as f32 * 1023.0).round() as i32);
    }
    assert!(levels.len() > 400, "{what} HEVC Main10: {} luma levels from a 1024-step ramp", levels.len());
}

/// Review 4 S-28: an AV1 NVENC export with B-frames (hidden frames shown later
/// by a show-existing-frame header) keeps its timing: 60 samples, one per shown frame, every one
/// with composition offset 0 and no edit list; at least one sample holds a hidden frame; the
/// frames decode back in order (a 160 px red bar moving 6 px a frame over a gradient: its edges are
/// where they should be) and within PSNR 30 dB of a B-frame-free export (key frame every 2 frames, which
/// turns B-frames off). GPU: `cargo test -p effectcraft-export --profile gate --test it
/// nvenc::nvenc_av1_b_frames -- --ignored --nocapture`.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn nvenc_av1_b_frames_keep_time_and_order() {
    use effectcraft_project::{Keyframe, Value};
    const N: i64 = 60;
    let x0 = 100.0;
    let mut p = Project::default();
    let rate = FrameRate::new(24, 1);
    let mut comp = Comp::new(W, H, rate, rate.tick_of(N));
    comp.background = BG;
    let sid = p.add_item("Bar", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 160, height: H, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Bar", LayerSource::Solid { item: sid }, (160, H), None);
    l.props.prop_mut("transform/position").expect("position").keys = vec![
        Keyframe::new(Tick::ZERO, Value::Vec3([x0, H as f64 / 2.0, 0.0])),
        Keyframe::new(rate.tick_of(N), Value::Vec3([x0 + 6.0 * N as f64, H as f64 / 2.0, 0.0])),
    ];
    comp.layers.push(l);
    // Under it a gradient, so the codec has detail to lose.
    let gid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5; 3], width: W, height: H, pixel_aspect: 1.0 }));
    let mut g = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: gid }, (W, H), None);
    let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
    let mut next = p.next_id;
    let fx = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, [W as f64, H as f64]);
    p.next_id = next;
    g.props.sub_mut("effects").expect("effects").children.push(fx.into());
    comp.layers.push(g);
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let dir = out_dir("av1-bframes");
    let om = module(OutputFormat::Av1);
    let (with, log) = run(&p, cid, &om, &dir.join("bframes.mp4"));
    if !used_nvenc(&log) {
        return;
    }
    let mut flat = om.clone();
    flat.keyframe_interval = 2;
    let (without, _) = run(&p, cid, &flat, &dir.join("flat.mp4"));

    let bytes = std::fs::read(&with).expect("read");
    let mov = craft_media::isobmff::open(&bytes[..]).expect("demux");
    let t = mov.tracks.iter().find(|t| t.kind == craft_media::isobmff::TrackKind::Video).expect("video track");
    assert_eq!(t.samples.len() as i64, N, "one sample per shown frame");
    assert!(t.samples.iter().all(|s| s.pts == s.dts), "AV1 samples carry no composition offset");
    assert!(t.samples.windows(2).all(|w| w[1].dts == w[0].dts + w[0].duration as i64), "samples back to back");
    assert!(t.edits.iter().all(|e| e.media_time <= 0), "no edit list delay: {:?}", t.edits.iter().map(|e| e.media_time).collect::<Vec<_>>());
    let hidden = t
        .samples
        .iter()
        .filter(|s| {
            let tu = &bytes[s.offset as usize..][..s.size as usize];
            let mut i = 0;
            let mut frames = 0;
            while i < tu.len() {
                let h = tu[i];
                i += if h & 0x04 != 0 { 2 } else { 1 };
                let (mut size, mut shift) = (0usize, 0);
                loop {
                    let b = tu[i];
                    size |= ((b & 0x7F) as usize) << shift;
                    i += 1;
                    shift += 7;
                    if b & 0x80 == 0 {
                        break;
                    }
                }
                frames += usize::from(matches!((h >> 3) & 0x0F, 3 | 6));
                i += size;
            }
            frames > 1
        })
        .count();
    eprintln!("{hidden} of {N} samples hold a hidden frame");
    assert!(hidden > 0, "B-frames on, but no sample holds a hidden frame");

    let pool = MediaPool::new();
    let (fa, fb) = (effectcraft_media::probe(&with).expect("probe"), effectcraft_media::probe(&without).expect("probe flat"));
    assert_eq!(fa.frame_rate.frame_at(fa.duration - Tick(1)) + 1, N, "frame count from duration");
    let mut worst = f64::INFINITY;
    for k in 0..N {
        let a = pool.frame_at(&fa, fa.frame_rate.tick_of(k)).expect("decode");
        let b = pool.frame_at(&fb, fb.frame_rate.tick_of(k)).expect("decode flat");
        // The bar spans centre ± 80 px.
        let left = (x0 + 6.0 * k as f64 - 80.0) as u32;
        let y = a.height / 2;
        for (x, red) in [(left - 6, false), (left + 4, true), (left + 150, true), (left + 166, false)] {
            let px = a.data[a.idx(x, y)];
            assert_eq!(near(px, [1.0, 0.0, 0.0], 0.1), red, "frame {k} x {x}: {px:?}, red {red}");
        }
        let mse = a.data.iter().zip(&b.data).map(|(p, q)| (0..3).map(|c| ((p[c] - q[c]) as f64).powi(2)).sum::<f64>() / 3.0).sum::<f64>() / a.data.len() as f64;
        worst = worst.min(10.0 * (1.0 / mse.max(1e-12)).log10());
    }
    eprintln!("worst PSNR against the B-frame-free export: {worst:.1} dB");
    assert!(worst >= 30.0, "worst PSNR {worst:.1} dB");
    oracle(&with, &format!("av1|{W}|{H}|yuv420p|{N}"));
}

/// D32's numbers: a dark grainy gradient (a ramp with Add Grain at 25 % over
/// black) under two moving bars, `w`×`h`, 48 frames.
fn dark_comp(w: u32, h: u32) -> (Project, ItemId) {
    use effectcraft_project::{Keyframe, Value};
    let mut p = Project::default();
    let rate = FrameRate::new(24, 1);
    let mut comp = Comp::new(w, h, rate, rate.tick_of(FRAMES as i64));
    comp.background = [0.0; 3];
    for (k, (color, bw)) in [([0.9, 0.3, 0.1], w / 8), ([0.2, 0.6, 0.9], w / 5)].into_iter().enumerate() {
        let sid = p.add_item("Bar", Label::Red, None, ItemKind::Solid(Solid { color, width: bw, height: h / 2, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "Bar", LayerSource::Solid { item: sid }, (bw, h / 2), None);
        let y = h as f64 * (0.3 + 0.4 * k as f64);
        l.props.prop_mut("transform/position").expect("position").keys = vec![
            Keyframe::new(Tick::ZERO, Value::Vec3([w as f64 * 0.2, y, 0.0])),
            Keyframe::new(rate.tick_of(FRAMES as i64), Value::Vec3([w as f64 * (0.8 - 0.3 * k as f64), y, 0.0])),
        ];
        comp.layers.push(l);
    }
    let gid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5; 3], width: w, height: h, pixel_aspect: 1.0 }));
    let mut g = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: gid }, (w, h), None);
    let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
    let mut next = p.next_id;
    let fx = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, [w as f64, h as f64]);
    p.next_id = next;
    g.props.sub_mut("effects").expect("effects").children.push(fx.into());
    let grain = effectcraft_effects::find("ec.noise.addgrain").expect("add grain");
    let mut next = p.next_id;
    let fx = effectcraft_effects::instantiate(grain, &mut build::Ids(&mut next), grain.name, [w as f64, h as f64]);
    p.next_id = next;
    g.props.sub_mut("effects").expect("effects").children.push(fx.into());
    if let Some(prop) = g.props.prop_mut("transform/opacity") {
        prop.value = Value::Scalar(25.0);
    }
    comp.layers.push(g);
    let cid = p.add_item("Dark", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// PSNR (dB) of every 8th frame of `a` against `b`.
fn psnr(a: &Path, b: &Path) -> f64 {
    let pool = MediaPool::new();
    let (fa, fb) = (effectcraft_media::probe(a).expect("probe"), effectcraft_media::probe(b).expect("probe reference"));
    let (mut sum, mut n) = (0.0, 0usize);
    for k in (0..FRAMES as i64).step_by(8) {
        let x = pool.frame_at(&fa, fa.frame_rate.tick_of(k)).expect("decode");
        let y = pool.frame_at(&fb, fb.frame_rate.tick_of(k)).expect("decode reference");
        sum += x.data.iter().zip(&y.data).map(|(p, q)| (0..3).map(|c| ((p[c] - q[c]) as f64).powi(2)).sum::<f64>()).sum::<f64>();
        n += x.data.len() * 3;
    }
    10.0 * (n as f64 / sum.max(1e-12)).log10()
}

/// The export time and quality of NVENC two-pass (quarter-resolution first
/// pass) against one pass, at 1080p (4 Mbit/s) and 4K (12 Mbit/s), AV1 and HEVC, interleaved
/// (3 rounds of off / on), PSNR against a 200 Mbit/s HEVC export of the same comp. GPU:
/// `cargo test -p effectcraft-export --profile gate --test it nvenc::bench_nvenc_multi_pass -- --ignored --nocapture`.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn bench_nvenc_multi_pass() {
    use effectcraft_export::set_nvenc_multi_pass;
    for (w, h, kbps) in [(1920u32, 1080u32, 4000u32), (3840, 2160, 12000)] {
        let (p, cid) = dark_comp(w, h);
        let dir = out_dir(&format!("multipass-{w}"));
        set_nvenc_multi_pass(false);
        let mut hi = module(OutputFormat::Hevc);
        hi.bitrate_auto = false;
        hi.bitrate_kbps = 200_000;
        let (reference, log) = run(&p, cid, &hi, &dir.join("reference.mp4"));
        if !used_nvenc(&log) {
            return;
        }
        for format in [OutputFormat::Av1, OutputFormat::Hevc] {
            let mut times: [Vec<f64>; 2] = [vec![], vec![]];
            let mut enc: [Vec<f64>; 2] = [vec![], vec![]];
            let mut q = [0.0; 2];
            for round in 0..3 {
                for (i, on) in [false, true].into_iter().enumerate() {
                    set_nvenc_multi_pass(on);
                    let mut om = module(format);
                    om.bitrate_auto = false;
                    om.bitrate_kbps = kbps;
                    let path = dir.join(format!("{format:?}-{on}.mp4"));
                    let t0 = std::time::Instant::now();
                    let (path, log) = run(&p, cid, &om, &path);
                    times[i].push(t0.elapsed().as_secs_f64());
                    // The render log's "encode N s" (the encoder's busy time).
                    let busy = log.split(", encode ").nth(1).and_then(|s| s.split(' ').next()).and_then(|s| s.parse::<f64>().ok());
                    enc[i].push(busy.unwrap_or(f64::NAN));
                    if round == 0 {
                        q[i] = psnr(&path, &reference);
                    }
                }
            }
            set_nvenc_multi_pass(false);
            for t in times.iter_mut().chain(enc.iter_mut()) {
                t.sort_by(f64::total_cmp);
            }
            let fps = |t: &[f64]| FRAMES as f64 / t[1];
            eprintln!(
                "{w}x{h} {format:?} {kbps} kbit/s: one pass {:.1} fps ({:.2?} s, encode {:.2?} s), two-pass {:.1} fps ({:.2?} s, encode {:.2?} s), wall {:+.1} %, encode {:+.1} %; PSNR {:.2} → {:.2} dB",
                fps(&times[0]),
                times[0],
                enc[0],
                fps(&times[1]),
                times[1],
                enc[1],
                (times[1][1] / times[0][1] - 1.0) * 100.0,
                (enc[1][1] / enc[0][1] - 1.0) * 100.0,
                q[0],
                q[1]
            );
        }
    }
}

/// The environment variable that makes [`nvenc_after_a_cuda_fault_in_own_process`]
/// do its work (only in the child process [`an_explicit_nvenc_export_works_after_a_cuda_fault`] starts).
#[cfg(windows)]
const FAULT_CHILD_ENV: &str = "EFFECTCRAFT_TEST_2011_CHILD";

/// After a CUDA fault (injected: the next driver result reads
/// `CUDA_ERROR_ILLEGAL_ADDRESS`) the export that met it fails or encodes in software, and the next
/// explicit NVIDIA NVENC export resets the context and encodes on the GPU again: it failed until
/// EffectCraft restarted. The fault is process-wide, so it runs in a child process of this test
/// binary (the other NVENC tests keep their context).
#[cfg(windows)]
#[test]
fn an_explicit_nvenc_export_works_after_a_cuda_fault() {
    let exe = std::env::current_exe().expect("this test binary");
    let out = Command::new(exe)
        .args(["nvenc::nvenc_after_a_cuda_fault_in_own_process", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
        .env(FAULT_CHILD_ENV, "1")
        .output()
        .expect("run the child");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    eprintln!("{text}");
    assert!(out.status.success() && text.contains("1 passed"), "the child failed:\n{text}");
}

/// The child of [`an_explicit_nvenc_export_works_after_a_cuda_fault`].
#[cfg(windows)]
#[test]
#[ignore = "runs in its own process, started by an_explicit_nvenc_export_works_after_a_cuda_fault"]
fn nvenc_after_a_cuda_fault_in_own_process() {
    if std::env::var_os(FAULT_CHILD_ENV).is_none() {
        return;
    }
    let (p, cid) = project(W, H);
    let om = module(OutputFormat::H264);
    let dir = out_dir("after_fault");
    let (path, log) = run(&p, cid, &om, &dir.join("before.mp4"));
    if !used_nvenc(&log) {
        return;
    }
    check(&path);
    effectcraft_nvcodec::inject_fault();
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let faulted = dir.join("faulted.mp4").to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &faulted,
        sink: None,
        options: JobOptions { log: RenderLog::PlusSettings, ..Default::default() },
        nested_switches: true,
    };
    match export(&job, &mut |_| true) {
        Err(e) => assert!(e.to_string().contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{e}"),
        Ok(r) => {
            let log = r.log.as_deref().map(|l| std::fs::read_to_string(l).unwrap_or_default()).unwrap_or_default();
            assert!(log.contains("NVENC unavailable") && log.contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "the faulted export used software:\n{log}");
        }
    }
    assert!(effectcraft_nvcodec::context_faulted(), "the fault was seen");
    let (path, log) = run(&p, cid, &om, &dir.join("after.mp4"));
    assert!(used_nvenc(&log), "NVENC again after the reset:\n{log}");
    check(&path);
    assert_eq!(effectcraft_nvcodec::context_resets(), 1);
    assert!(!effectcraft_nvcodec::context_faulted());
}

/// Hollistic: a [`project`] of `frames` frames.
fn long_project(frames: u64) -> (Project, ItemId) {
    let (mut p, cid) = project(W, H);
    if let Some(ItemKind::Comp(c)) = p.item_mut(cid).map(|i| &mut i.kind) {
        let c = std::sync::Arc::make_mut(c);
        c.duration = Tick::from_seconds_f64(frames as f64 / 24.0);
        for l in &mut c.layers {
            l.out_point = c.duration;
        }
    }
    (p, cid)
}

/// Hollistic: NVENC fails at frame 110 of 150 (as a GPU timeout's CUDA fault did 11 minutes into
/// a 3½-hour export): a new NVENC session carries on from the open group of pictures' key frame
/// (frame 96: 2-second groups at 24 fps) instead of restarting the movie in software. Every frame
/// is there with its picture, the stream decodes cleanly (one header, one track), and the render
/// log says what happened, for Automatic and for an explicit NVENC choice, H.264 and HEVC.
#[test]
fn a_failed_nvenc_session_is_followed_by_a_new_one_mid_movie() {
    const N: u64 = 150;
    let dir = out_dir("resume_mid_movie");
    let (p, cid) = long_project(N);
    for format in [OutputFormat::H264, OutputFormat::Hevc] {
        for encoder in [VideoEncoder::Auto, VideoEncoder::Nvenc] {
            let om = OutputModule { encoder, ..module(format) };
            effectcraft_export::force_nvenc_failure_after(Some(110));
            effectcraft_export::force_nvenc_resume(true);
            let (path, log) = run(&p, cid, &om, &dir.join(format!("{format:?}-{encoder:?}.mp4")));
            effectcraft_export::force_nvenc_failure_after(None);
            effectcraft_export::force_nvenc_resume(false);
            if log.contains("NVENC unavailable") {
                return eprintln!("skipping: no NVENC on this machine");
            }
            assert!(
                log.contains("a new NVENC session carried on from frame 96 (14 frame(s) rendered again)"),
                "{format:?} {encoder:?}: the render log says it carried on:\n{log}"
            );
            assert!(!log.contains("-> software"), "{format:?} {encoder:?}: no software restart:\n{log}");
            assert!(log.contains(&format!("Result: Done ({N} frames")), "{format:?} {encoder:?}:\n{log}");
            let f = effectcraft_media::probe(&path).expect("probe our output");
            assert_eq!(f.frame_rate.frame_at(f.duration - Tick(1)) as u64 + 1, N, "frame count from duration");
            let pool = MediaPool::new();
            for k in [0, 47, 48, 95, 96, 97, 109, 110, 111, 143, 144, N - 1] {
                let img = pool.frame_at(&f, f.frame_rate.tick_of(k as i64)).expect("decode");
                let c = img.data[img.idx(img.width / 2, img.height / 2)];
                let want = if k >= 12 { [1.0, 0.0, 0.0] } else { BG };
                assert!(near(c, want, 0.08), "{format:?} {encoder:?}: frame {k} centre {c:?}");
                assert!(near(img.data[img.idx(4, 4)], BG, 0.06), "{format:?} {encoder:?}: frame {k} corner");
            }
            let codec = if format == OutputFormat::H264 { "h264" } else { "hevc" };
            oracle(&path, &format!("{codec}|{W}|{H}|yuv420p|{N}"));
        }
    }
}
