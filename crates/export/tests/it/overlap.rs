//! Rendering the next batch while the current one encodes (`Cx::frames_while`) must not
//! change the output. Every movie writer exports a comp longer than several batches twice,
//! overlapped and serial, and the files must be byte-identical.
//!
//! The comp: 64×48 @ 10 fps, 5 s (50 frames). Four solids start at frames 5, 17, 29 and 41,
//! each on top of the last, so every stretch of frames looks different and a frame encoded out
//! of order would change the file.
//!
//! The streaming pipeline (`Cx::stream`): every pipeline shape writes the same
//! files, audio included; a cancel stops within a window; the stage timings add up.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan, WebmVideoCodec};
use effectcraft_export::{Job, export, set_render_overlap};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 64;
const H: u32 = 48;
const FRAMES: u64 = 50;

fn out_dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/overlap");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    comp.background = [0.1, 0.1, 0.4];
    for (k, (start, color, width)) in
        [(5, [1.0, 0.0, 0.0], 48), (17, [0.0, 1.0, 0.0], 32), (29, [1.0, 1.0, 0.0], 16), (41, [1.0, 1.0, 1.0], 8)].into_iter().enumerate()
    {
        let sid = p.add_item(&format!("Solid {k}"), Label::Red, None, ItemKind::Solid(Solid { color, width, height: H, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("Solid {k}"), LayerSource::Solid { item: sid }, (width, H), None);
        l.in_point = comp.frame_rate.tick_of(start);
        comp.layers.insert(0, l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn run(p: &Project, cid: ItemId, om: &OutputModule, path: &Path) -> Vec<u8> {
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
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES);
    std::fs::read(&r.path).expect("read output")
}

#[test]
fn overlapped_and_serial_exports_are_byte_identical() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = out_dir();
    let (p, cid) = project();
    let mut webm_av1 = OutputModule::for_format(OutputFormat::WebM);
    webm_av1.webm_codec = WebmVideoCodec::Av1;
    let cases = [
        ("h264.mp4", OutputModule::for_format(OutputFormat::H264)),
        ("hevc.mp4", OutputModule::for_format(OutputFormat::Hevc)),
        ("av1.mp4", OutputModule::for_format(OutputFormat::Av1)),
        ("prores.mov", OutputModule::for_format(OutputFormat::ProRes)),
        ("vp9.webm", OutputModule::for_format(OutputFormat::WebM)),
        ("av1.webm", webm_av1),
    ];
    for (name, mut om) in cases {
        om.audio = AudioOutput::Off;
        set_render_overlap(true);
        let overlapped = run(&p, cid, &om, &dir.join(format!("overlap_{name}")));
        set_render_overlap(false);
        let serial = run(&p, cid, &om, &dir.join(format!("serial_{name}")));
        set_render_overlap(true);
        assert!(!overlapped.is_empty(), "{name}: empty output");
        assert!(overlapped == serial, "{name}: overlapped export differs from serial ({} vs {} bytes)", overlapped.len(), serial.len());
    }
}

/// Timings for a heavier 1080p comp, overlapped vs serial:
/// `cargo test -p effectcraft-export --release --test overlap -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_overlap_1080p() {
    let dir = out_dir();
    let mut p = Project::default();
    let mut comp = Comp::new(1920, 1080, FrameRate::new(24, 1), Tick::from_seconds_f64(2.0));
    comp.background = [0.1, 0.1, 0.4];
    for k in 0..40u32 {
        let color = [(k % 5) as f32 / 4.0, (k % 3) as f32 / 2.0, (k % 7) as f32 / 6.0];
        let (w, h) = (1920 - k * 40, 1080 - k * 20);
        let sid = p.add_item(&format!("S{k}"), Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("S{k}"), LayerSource::Solid { item: sid }, (w, h), None);
        l.in_point = comp.frame_rate.tick_of((k / 2) as i64);
        comp.layers.insert(0, l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    for f in [OutputFormat::H264, OutputFormat::Hevc, OutputFormat::ProRes] {
        let mut om = OutputModule::for_format(f);
        om.audio = AudioOutput::Off;
        for on in [false, true] {
            set_render_overlap(on);
            let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
            let path = dir.join(format!("bench_{on}.{}", if f == OutputFormat::ProRes { "mov" } else { "mp4" })).to_string_lossy().to_string();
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
                options: Default::default(),
                nested_switches: true,
            };
            let t = std::time::Instant::now();
            export(&job, &mut |_| true).expect("export");
            eprintln!("{f:?} overlap={on}: {:.2} s for 48 frames", t.elapsed().as_secs_f64());
        }
    }
    set_render_overlap(true);
}

// ---------------------------------------------------------------- streaming

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_export::render_queue::{AudioFormat, Channels};
use effectcraft_export::{JobOptions, Report, Sink, set_stream_workers};
use effectcraft_project::{Footage, FootageKind};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;

/// The pipeline switches are process-wide: tests that change them run one at a time.
pub(crate) static PIPELINE: Mutex<()> = Mutex::new(());

/// How an export runs: streaming with `n` workers (0: the default), or the serial batches
/// (`set_render_overlap(false)`) on a pool of `n` threads (the batch size follows it).
#[derive(Clone, Copy, Debug)]
enum Mode {
    Streaming(usize),
    Serial(usize),
}

fn in_mode<R: Send>(mode: Mode, f: impl FnOnce() -> R + Send) -> R {
    let r = match mode {
        Mode::Streaming(n) => {
            set_render_overlap(true);
            set_stream_workers(n);
            f()
        }
        Mode::Serial(n) => {
            set_render_overlap(false);
            set_stream_workers(0);
            rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(f)
        }
    };
    set_render_overlap(true);
    set_stream_workers(0);
    r
}

/// Footage whose audio is a function of the source sample (so any block split reads the same
/// samples) and whose pictures are flat colours by source frame (10 fps); `slow_odd`: odd source
/// frames take 40 ms, `delay`: every frame takes that long. Counts its frame reads.
struct Tone {
    delay: std::time::Duration,
    slow_odd: bool,
    reads: AtomicUsize,
}

impl Tone {
    fn new() -> Tone {
        Tone { delay: std::time::Duration::ZERO, slow_odd: false, reads: AtomicUsize::new(0) }
    }
}

impl FootageSource for Tone {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        if !f.has_video {
            return None;
        }
        self.reads.fetch_add(1, Ordering::SeqCst);
        let n = t.to_units_floor(10);
        let d = if self.slow_odd && n % 2 == 1 { std::time::Duration::from_millis(40) } else { self.delay };
        std::thread::sleep(d);
        let v = (n % 10) as f32 / 10.0;
        Some(Arc::new(Image::filled(f.width, f.height, [v, 1.0 - v, 0.5, 1.0])))
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let i0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames)
                .flat_map(|i| {
                    let t = (i0 + i as i64) as f64 / f64::from(rate);
                    if (0.0..4.0).contains(&t) {
                        let tau = std::f64::consts::TAU;
                        [((t * tau * 440.0).sin() * 0.5) as f32, ((t * tau * 660.0).sin() * 0.3 + (t * tau * 3.0).sin() * 0.1) as f32]
                    } else {
                        [0.0, 0.0]
                    }
                })
                .collect(),
        )
    }
}

fn tone_footage() -> Footage {
    Footage { path: "tone.wav".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(4.0), has_audio: true, ..Default::default() }
}

fn picture_footage() -> Footage {
    Footage {
        path: "pictures.mov".into(),
        kind: FootageKind::Video,
        width: W,
        height: H,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::new(10, 1),
        duration: Tick::from_seconds_f64(20.0),
        has_video: true,
        ..Default::default()
    }
}

/// The solids of [`project`] plus the tone: frames and sound differ all the way through.
fn av_project() -> (Project, ItemId) {
    let (mut p, cid) = project();
    let fid = p.add_item("tone.wav", Label::SeaFoam, None, ItemKind::Footage(tone_footage()));
    let comp = p.comp(cid).expect("comp").clone();
    let l = build::layer(&mut p, &comp, "tone", LayerSource::Footage { item: fid }, (0, 0), None);
    p.comp_mut(cid).expect("comp").layers.push(l);
    (p, cid)
}

/// Every file an export wrote (through a sink), and its report.
fn export_files(p: &Project, cid: ItemId, footage: &dyn FootageSource, om: &OutputModule, path: &str) -> (BTreeMap<String, Vec<u8>>, Report) {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let files: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Default::default();
    let into = files.clone();
    let sink: Box<Sink> = Box::new(move |name: &str, bytes: Vec<u8>| {
        into.lock().expect("files").insert(name.to_string(), bytes);
    });
    let job = Job {
        project: p,
        footage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path,
        sink: Some(&*sink),
        options: JobOptions::default(),
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    let files = std::mem::take(&mut *files.lock().expect("files"));
    (files, r)
}

/// The output modules every pipeline shape must write identically (audio Auto: on where the
/// format has audio).
fn every_format() -> Vec<(&'static str, OutputModule)> {
    let mut webm_av1 = OutputModule::for_format(OutputFormat::WebM);
    webm_av1.webm_codec = WebmVideoCodec::Av1;
    let mut prores_alpha = OutputModule::for_format(OutputFormat::ProRes);
    prores_alpha.channels = Channels::Rgba;
    vec![
        ("h264.mp4", OutputModule::for_format(OutputFormat::H264)),
        ("hevc.mp4", OutputModule::for_format(OutputFormat::Hevc)),
        ("av1.mp4", OutputModule::for_format(OutputFormat::Av1)),
        ("prores.mov", OutputModule::for_format(OutputFormat::ProRes)),
        ("prores4444.mov", prores_alpha),
        ("uncompressed.mov", OutputModule::for_format(OutputFormat::Uncompressed)),
        ("vp9.webm", OutputModule::for_format(OutputFormat::WebM)),
        ("av1.webm", webm_av1),
        ("seq_[#####].png", OutputModule::for_format(OutputFormat::PngSequence)),
        ("anim.gif", OutputModule::for_format(OutputFormat::Gif)),
        ("tone.wav", OutputModule::for_format(OutputFormat::Wav)),
    ]
}

/// Streaming (default workers, 1 and 3 workers) and the serial batches (pools of
/// 2 and 5 threads, so batches of 2 and 5 frames) write the same bytes for every format, audio
/// included: the frames reach the encoders in order, and each one's audio is mixed and written
/// right after it whatever the pipeline's shape.
#[test]
fn streaming_serial_and_batched_exports_are_byte_identical() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = av_project();
    let tone = Tone::new();
    for (name, om) in every_format() {
        let path = format!("/out/{name}");
        let reference = in_mode(Mode::Streaming(0), || export_files(&p, cid, &tone, &om, &path).0);
        assert!(!reference.is_empty() && reference.values().all(|b| !b.is_empty()), "{name}: empty output");
        if om.format.is_sequence() {
            assert_eq!(reference.len() as u64, FRAMES, "{name}: one file per frame");
        }
        for mode in [Mode::Streaming(1), Mode::Streaming(3), Mode::Serial(2), Mode::Serial(5)] {
            let files = in_mode(mode, || export_files(&p, cid, &tone, &om, &path).0);
            assert_eq!(files.keys().collect::<Vec<_>>(), reference.keys().collect::<Vec<_>>(), "{name} {mode:?}: other files");
            for (file, bytes) in &files {
                assert!(bytes == &reference[file], "{name} {mode:?}: {file} differs ({} vs {} bytes)", bytes.len(), reference[file].len());
            }
        }
    }
}

/// The comp of clips at 50 % and 150 % speed, a reversed clip and a level fade
/// (and with `compressor`, a Compressor on the fast clip, whose state carries across blocks).
fn stretched_project(compressor: bool) -> (Project, ItemId) {
    use effectcraft_keyframe::{Keyframe, Value};
    let mut p = Project::default();
    let rate = FrameRate::new(24, 1);
    let mut comp = Comp::new(W, H, rate, Tick::from_seconds_f64(2.0));
    comp.background = [0.2, 0.2, 0.2];
    let secs = Tick::from_seconds_f64;
    // (start, in, out, stretch %)
    for (k, (start, inp, out, stretch)) in [(0.0, 0.0, 0.5, 50.0), (0.5, 0.5, 1.25, 150.0), (2.0, 1.25, 2.0, -100.0)].into_iter().enumerate() {
        let fid = p.add_item(&format!("tone {k}"), Label::SeaFoam, None, ItemKind::Footage(tone_footage()));
        let mut l = build::layer(&mut p, &comp, &format!("tone {k}"), LayerSource::Footage { item: fid }, (0, 0), None);
        (l.start_time, l.in_point, l.out_point, l.stretch) = (secs(start), secs(inp), secs(out), stretch);
        if k == 1 {
            let levels = l.props.prop_mut("audio/levels").expect("audio levels");
            levels.keys = vec![Keyframe::new(secs(0.5), Value::Vec2([0.0, 0.0])), Keyframe::new(secs(1.25), Value::Vec2([-24.0, -24.0]))];
            if compressor {
                let spec = effectcraft_effects::find("ec.audio.compressor").expect("compressor");
                let mut next = p.next_id;
                let g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [W as f64, H as f64]);
                p.next_id = next;
                l.props.sub_mut("effects").expect("effects").children.push(g.into());
            }
        }
        comp.layers.push(l);
    }
    // A picture that changes every frame, so the video track isn't trivial either.
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 16, height: H, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (16, H), None);
    l.props.prop_mut("transform/position").expect("position").keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([8.0, 24.0, 0.0])), Keyframe::new(secs(2.0), Value::Vec3([56.0, 24.0, 0.0]))];
    comp.layers.push(l);
    let cid = p.add_item("Stretched", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// Decoded stereo samples of an exported file (through the footage path).
fn decoded_audio(dir: &Path, name: &str, bytes: &[u8]) -> Vec<f32> {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    // The comp's 2 s, whatever each container says its duration is.
    let n = 96_000;
    let pool = effectcraft_media::MediaPool::new();
    FootageSource::audio(&pool, ItemId(1), &f, Tick::ZERO, n, 48_000).expect("audio")
}

/// Stretched, reversed and faded clips: the movie's audio track
/// is the same bytes whatever the pipeline's shape, and its samples are the WAV export's (mixed
/// in one-second blocks instead of one frame at a time): bit for bit without a stateful effect,
/// within 1e-4 with a Compressor.
#[test]
fn stretched_audio_is_identical_across_pipeline_shapes() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/stretched");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let tone = Tone::new();
    for compressor in [false, true] {
        let (p, cid) = stretched_project(compressor);
        let mut mov = OutputModule::for_format(OutputFormat::ProRes);
        mov.audio = AudioOutput::On;
        mov.audio_format = AudioFormat::F32;
        mov.audio_sample_rate = 48_000;
        let mut wav = OutputModule::for_format(OutputFormat::Wav);
        wav.audio_format = AudioFormat::F32;
        wav.audio_sample_rate = 48_000;
        let mut aac = OutputModule::for_format(OutputFormat::H264);
        aac.audio = AudioOutput::On;
        for om in [&mov, &aac] {
            let reference = in_mode(Mode::Streaming(0), || export_files(&p, cid, &tone, om, "/out/stretched").0);
            for mode in [Mode::Streaming(1), Mode::Streaming(5), Mode::Serial(3)] {
                let files = in_mode(mode, || export_files(&p, cid, &tone, om, "/out/stretched").0);
                assert!(files == reference, "{:?} compressor {compressor} {mode:?}: the movie differs", om.format);
            }
        }
        let movie = in_mode(Mode::Streaming(0), || export_files(&p, cid, &tone, &mov, "/out/stretched.mov").0);
        let wave = in_mode(Mode::Streaming(0), || export_files(&p, cid, &tone, &wav, "/out/stretched.wav").0);
        let a = decoded_audio(&dir, &format!("c{compressor}.mov"), movie.values().next().expect("mov"));
        let b = decoded_audio(&dir, &format!("c{compressor}.wav"), wave.values().next().expect("wav"));
        assert_eq!(a.len(), b.len(), "compressor {compressor}: sample count");
        assert!(a.iter().any(|v| v.abs() > 0.01), "compressor {compressor}: silent");
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let limit = if compressor { 1e-4 } else { 0.0 };
        assert!(worst <= limit, "compressor {compressor}: movie and WAV samples differ by {worst}");
    }
}

/// Progress comes per frame and a cancel takes effect at once: the export stops
/// with `Cancelled` while the frames still render, renders at most a window past the frame the
/// callback stopped at, and removes its partial file.
#[test]
fn a_cancel_stops_the_stream_within_a_window() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(6.0));
    comp.background = [0.0, 0.0, 0.0];
    let fid = p.add_item("pictures", Label::SeaFoam, None, ItemKind::Footage(picture_footage()));
    let l = build::layer(&mut p, &comp, "pictures", LayerSource::Footage { item: fid }, (W, H), None);
    comp.layers.push(l);
    let cid = p.add_item("Slow", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let tone = Tone { delay: std::time::Duration::from_millis(30), ..Tone::new() };
    let dir = out_dir_named("cancel");
    let path = dir.join("cancelled.mov").to_string_lossy().to_string();
    let om = OutputModule::for_format(OutputFormat::ProRes);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let job = Job {
        project: &p,
        footage: &tone,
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
    let mut seen: Vec<u64> = vec![];
    let r = export(&job, &mut |pr| {
        seen.push(pr.done);
        pr.done < 7
    });
    assert!(matches!(r, Err(effectcraft_export::ExportError::Cancelled)), "{r:?}");
    let at = *seen.last().expect("progress");
    assert!((7..60).contains(&at), "stopped at frame {at}");
    assert!(seen.windows(2).all(|w| w[0] <= w[1]), "progress went back: {seen:?}");
    let window = 2 * std::thread::available_parallelism().map_or(4, |n| n.get());
    let rendered = tone.reads.load(Ordering::SeqCst) as u64;
    assert!(rendered <= at + window as u64 + 1, "{rendered} frames rendered after a cancel at {at} (window {window})");
    assert!(!Path::new(&path).exists(), "the partial movie was not removed");
}

fn out_dir_named(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/streaming").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// Odd frames 40 ms, even frames instant, 48 frames: the stream keeps every
/// worker busy, the 8-frame batches wait for their slowest frame. Timing, so ignored:
/// `cargo test -p effectcraft-export --profile gate --test overlap -- --ignored streaming_beats --nocapture`.
#[test]
#[ignore = "timing"]
fn streaming_beats_batches_on_uneven_frames() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(4.8));
    comp.background = [0.0, 0.0, 0.0];
    let fid = p.add_item("pictures", Label::SeaFoam, None, ItemKind::Footage(picture_footage()));
    let l = build::layer(&mut p, &comp, "pictures", LayerSource::Footage { item: fid }, (W, H), None);
    comp.layers.push(l);
    let cid = p.add_item("Uneven", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let tone = Tone { slow_odd: true, ..Tone::new() };
    let om = OutputModule::for_format(OutputFormat::ProRes);
    let time = |mode| {
        let t = std::time::Instant::now();
        let (_, r) = in_mode(mode, || export_files(&p, cid, &tone, &om, "/out/uneven.mov"));
        assert_eq!(r.frames, 48);
        t.elapsed().as_secs_f64()
    };
    let batches = time(Mode::Serial(8));
    let streaming = time(Mode::Streaming(8));
    eprintln!("48 uneven frames on 8 threads: batches {batches:.3} s, streaming {streaming:.3} s");
    assert!(streaming <= 0.8 * batches, "streaming {streaming:.3} s vs batches {batches:.3} s");
}

/// Every stage is counted once: the worker side fits in wall × threads, the
/// export thread's side in the wall time; a movie with sound mixes and encodes audio.
#[test]
fn timings_add_up() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = av_project();
    let tone = Tone::new();
    for mode in [Mode::Streaming(0), Mode::Serial(4)] {
        let (_, r) = in_mode(mode, || export_files(&p, cid, &tone, &OutputModule::for_format(OutputFormat::H264), "/out/t.mp4"));
        let t = r.timings.expect("timings");
        assert!(t.rows().iter().all(|(_, v)| *v >= 0.0 && v.is_finite()), "{mode:?}: {t:?}");
        assert!(t.threads >= 1 && t.wall > 0.0, "{mode:?}: {t:?}");
        let eps = 0.05;
        assert!(t.render_busy + t.render_idle + t.pixels <= t.wall * t.threads as f64 + eps, "{mode:?}: worker side {t:?}");
        assert!(t.encode + t.encoder_idle + t.audio_mix + t.audio_encode + t.mux <= t.wall + eps, "{mode:?}: export thread {t:?}");
        assert!(t.render_busy > 0.0 && t.encode > 0.0 && t.audio_mix > 0.0 && t.audio_encode > 0.0 && t.mux > 0.0, "{mode:?}: {t:?}");
        assert!(["decode-bound", "render-bound", "encode-bound", "audio-bound"].contains(&t.bottleneck()));
        assert!(t.line().contains(t.bottleneck()));
    }
}

/// A PNG sequence encodes (on the frame workers) and mixes no audio; the
/// render log carries the `Timings:` line.
#[test]
fn png_timings_have_encode_and_no_audio() {
    let _one = PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = project();
    let dir = out_dir_named("png");
    let path = dir.join("f_[#####].png").to_string_lossy().to_string();
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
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
        options: JobOptions { log: effectcraft_export::render_queue::RenderLog::PlusSettings, ..Default::default() },
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    let t = r.timings.expect("timings");
    assert!(t.encode > 0.0, "{t:?}");
    assert!(t.encode_on_workers, "a sequence encodes on the frame workers: {t:?}");
    assert_eq!((t.audio_mix, t.audio_encode), (0.0, 0.0), "{t:?}");
    let log = std::fs::read_to_string(r.log.expect("render log")).expect("read log");
    assert!(log.lines().any(|l| l.starts_with("Timings: render ")), "{log}");
    assert!(!log.contains("Note: Timings"), "the timings are not a warning note");
}
