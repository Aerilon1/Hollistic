//! One render for several Output Modules (`export_many`): every module's files
//! are byte for byte its single-module export, the comp renders once, a failing module stops only
//! itself, a cancel stops (and cleans up) every module, and each module normalises its own audio.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{ExportError, Feed, FeedCharges, Job, Report, Sink, can_share, export, export_many, set_render_overlap};
use effectcraft_project::audio_mix::{LoudnessMode, LoudnessNorm};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_render::frame_budget::FrameBudget;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 64;
const H: u32 = 48;
const FPS: i64 = 10;
const FRAMES: u64 = 24;

/// A movie whose frame at `t` is a gradient that moves with `t`, and whose audio is a tone with
/// bursts; every picture read is counted.
#[derive(Default)]
struct Counting(AtomicU64, std::time::Duration);

impl FootageSource for Counting {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(self.1);
        let s = t.seconds() as f32;
        let mut img = Image::new(f.width, f.height);
        for (i, p) in img.data.iter_mut().enumerate() {
            let (x, y) = ((i as u32 % f.width) as f32 / f.width as f32, (i as u32 / f.width) as f32 / f.height as f32);
            *p = [(x + s * 0.3) % 1.0, y, (s * 0.7) % 1.0, 1.0];
        }
        Some(Arc::new(img))
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let i0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let n = (i0 + i) as f64 / f64::from(rate);
                    let v = ((n * 440.0 * std::f64::consts::TAU).sin() * if (n * 4.0).fract() < 0.5 { 0.3 } else { 0.05 }) as f32;
                    [v, v * 0.8]
                })
                .collect(),
        )
    }
}

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let d = Tick::from_seconds_f64(FRAMES as f64 / FPS as f64);
    let mut comp = Comp::new(W, H, FrameRate::new(FPS, 1), d);
    comp.background = [0.1, 0.1, 0.4];
    let footage = Footage {
        path: "take.mp4".into(),
        kind: FootageKind::Video,
        width: W,
        height: H,
        duration: d,
        has_video: true,
        has_audio: true,
        frame_rate: FrameRate::new(FPS, 1),
        ..Default::default()
    };
    let fid = p.add_item("take.mp4", Default::default(), None, ItemKind::Footage(footage));
    let l = build::layer(&mut p, &comp, "take", LayerSource::Footage { item: fid }, (W, H), None);
    comp.layers.push(l);
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 16, height: H, pixel_aspect: 1.0 }));
    let mut s = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (16, H), None);
    s.in_point = comp.frame_rate.tick_of(7);
    comp.layers.insert(0, s);
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn settings() -> RenderSettings {
    RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() }
}

fn ext(f: OutputFormat) -> &'static str {
    match f {
        OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 => "mp4",
        OutputFormat::ProRes | OutputFormat::Uncompressed => "mov",
        OutputFormat::WebM => "webm",
        OutputFormat::Gif => "gif",
        OutputFormat::Wav => "wav",
        OutputFormat::Aiff => "aif",
        OutputFormat::PngSequence => "png",
        OutputFormat::JpegSequence => "jpg",
        OutputFormat::TiffSequence => "tif",
        OutputFormat::ExrSequence => "exr",
        OutputFormat::TargaSequence => "tga",
    }
}

fn path_of(prefix: &str, m: usize, om: &OutputModule) -> String {
    let seq = if om.format.is_sequence() { "_[#####]" } else { "" };
    format!("{prefix}/m{m}{seq}.{}", ext(om.format))
}

fn job<'a>(
    p: &'a Project,
    cid: ItemId,
    src: &'a dyn FootageSource,
    s: &'a RenderSettings,
    om: &'a OutputModule,
    path: &'a str,
    sink: Option<&'a Sink>,
) -> Job<'a> {
    Job {
        project: p,
        footage: src,
        expr: None,
        accel: None,
        comp: cid,
        settings: s,
        output: om,
        path,
        sink,
        options: Default::default(),
        nested_switches: true,
    }
}

type Files = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

fn sink(files: &Files) -> Box<Sink> {
    let files = files.clone();
    Box::new(move |path: &str, data: Vec<u8>| {
        files.lock().unwrap_or_else(|e| e.into_inner()).insert(path.replace('\\', "/"), data);
    })
}

/// `modules` exported one by one and through one render: the files (by name, without the
/// prefix), the reports and the picture reads of each way.
fn both(modules: &[OutputModule]) -> ((BTreeMap<String, Vec<u8>>, u64), (BTreeMap<String, Vec<u8>>, u64), Vec<Result<Report, ExportError>>) {
    let (p, cid) = project();
    let s = settings();
    let strip = |files: &Files, prefix: &str| -> BTreeMap<String, Vec<u8>> {
        files.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(k, v)| (k.trim_start_matches(prefix).to_string(), v.clone())).collect()
    };
    let one: Files = Arc::default();
    let one_sink = sink(&one);
    let src = Counting::default();
    for (m, om) in modules.iter().enumerate() {
        let path = path_of("one", m, om);
        export(&job(&p, cid, &src, &s, om, &path, Some(&*one_sink)), &mut |_| true).expect("single-module export");
    }
    let single = (strip(&one, "one/"), src.0.load(Ordering::Relaxed));
    let many: Files = Arc::default();
    let many_sink = sink(&many);
    let src = Counting::default();
    let paths: Vec<String> = modules.iter().enumerate().map(|(m, om)| path_of("many", m, om)).collect();
    let jobs: Vec<Job> = modules.iter().zip(&paths).map(|(om, path)| job(&p, cid, &src, &s, om, path, Some(&*many_sink))).collect();
    assert!(can_share(&jobs));
    let mut last = 0;
    let results = export_many(&jobs, &mut |pr| {
        assert!(pr.done >= last && pr.done <= pr.total && pr.total == FRAMES, "{pr:?}");
        last = pr.done;
        true
    });
    ((single.0, single.1), (strip(&many, "many/"), src.0.load(Ordering::Relaxed)), results)
}

fn one() -> std::sync::MutexGuard<'static, ()> {
    crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn fanout_equals_separate_renders() {
    let _one = one();
    let modules: Vec<OutputModule> = OutputFormat::ALL
        .into_iter()
        .map(|f| {
            let mut om = OutputModule::for_format(f);
            om.audio = AudioOutput::On;
            om
        })
        .collect();
    let video = modules.iter().filter(|m| !m.format.is_audio_only()).count() as u64;
    let ((single, single_reads), (many, many_reads), results) = both(&modules);
    assert_eq!(results.len(), modules.len()); // Upstream added Targa Sequence
    for (r, om) in results.iter().zip(&modules) {
        let rep = r.as_ref().unwrap_or_else(|e| panic!("{:?}: {e}", om.format));
        assert!(rep.bytes > 0, "{:?}", om.format);
    }
    assert_eq!(single.keys().collect::<Vec<_>>(), many.keys().collect::<Vec<_>>(), "the same files");
    for (name, bytes) in &single {
        assert!(many.get(name) == Some(bytes), "{name} differs from its single-module export");
    }
    assert_eq!(single_reads, video * FRAMES, "one by one: each video module renders the comp");
    assert_eq!(many_reads, FRAMES, "shared: each frame read once");
}

#[test]
fn h264_and_a_half_size_png_sequence_match_their_own_exports() {
    let _one = one();
    let h264 = OutputModule::for_format(OutputFormat::H264);
    let mut png = OutputModule::for_format(OutputFormat::PngSequence);
    png.resize.enabled = true;
    (png.resize.width, png.resize.height) = (W / 2, H / 2);
    let ((single, _), (many, reads), results) = both(&[h264, png]);
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(single, many);
    assert_eq!(many.keys().filter(|k| k.ends_with(".png")).count() as u64, FRAMES);
    assert_eq!(reads, FRAMES);
}

#[test]
fn loudness_normalised_modules_each_get_their_own_gain() {
    let _one = one();
    let modules: Vec<OutputModule> = [-23.0, -14.0]
        .into_iter()
        .map(|t| {
            let mut om = OutputModule::for_format(OutputFormat::Wav);
            om.loudness = LoudnessNorm { mode: LoudnessMode::Target(t), ..LoudnessNorm::default() };
            om
        })
        .chain([OutputModule::for_format(OutputFormat::H264)])
        .collect();
    let ((single, _), (many, _), results) = both(&modules);
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(single, many, "each normalised as its own export");
    assert!(many.get("m0.wav") != many.get("m1.wav"), "two targets, two gains");
    let notes: Vec<String> =
        results.iter().take(2).filter_map(|r| r.as_ref().ok()).map(|r| r.notes.iter().map(|n| n.text.clone()).collect::<Vec<_>>().join(" ")).collect();
    assert!(notes[0].contains("-23") && notes[1].contains("-14"), "{notes:?}");
}

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/fanout").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

#[test]
fn a_failing_module_leaves_the_others_complete() {
    let _one = one();
    let dir = out_dir("failing");
    let (p, cid) = project();
    let s = settings();
    let src = Counting::default();
    let (h264, png) = (OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::PngSequence));
    let good = dir.join("good.mp4").to_string_lossy().to_string();
    // (a file where its folder should be)
    std::fs::write(dir.join("blocker"), b"x").expect("write");
    let bad = dir.join("blocker").join("f_[#####].png").to_string_lossy().to_string();
    let jobs = [job(&p, cid, &src, &s, &h264, &good, None), job(&p, cid, &src, &s, &png, &bad, None)];
    let r = export_many(&jobs, &mut |_| true);
    assert!(r[0].is_ok() && r[1].is_err(), "{r:?}");
    let shared = std::fs::read(&good).expect("the first module's file");
    let alone = dir.join("alone.mp4").to_string_lossy().to_string();
    export(&job(&p, cid, &src, &s, &h264, &alone, None), &mut |_| true).expect("export");
    assert!(shared == std::fs::read(&alone).expect("read"), "complete and the same as its own export");
}

/// The source of the cancel test: from 2.0 s on, frames wait until the cancel has
/// been asked for (60 s at most), so the render can't finish and no module can write every frame
/// before the cancel arrives. It used to rely on 40 ms frames, and on a loaded machine the PNG
/// module wrote all 24 (reported `Ok`) before the H.264 module had written the 4 that trigger the
/// cancel. The render polls the progress callback (and so the cancel) only between
/// frames, at most every 50 ms; with every worker held it could not come until the 60 s ran out,
/// whenever the render reached 2.0 s before the modules had written 4 frames (the very case the
/// hold is for; the whole `it` binary did, 2 of 6 runs). So the cancel also comes once the render
/// has asked for 1.0 s (`reached`), and the frames from 1.0 s to 2.0 s take 60 ms more each: ten
/// frames on two workers are at least 300 ms of consumed frames, so the callback runs after
/// `reached` before the render can wait for a held frame.
struct HeldUntilCancelled<'a> {
    src: Counting,
    cancelled: &'a std::sync::atomic::AtomicBool,
    reached: &'a std::sync::atomic::AtomicBool,
}

impl FootageSource for HeldUntilCancelled<'_> {
    fn frame(&self, id: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let s = t.seconds();
        if s >= 1.0 {
            self.reached.store(true, Ordering::Release);
        }
        if (1.0..2.0).contains(&s) {
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
        let t0 = std::time::Instant::now();
        while s >= 2.0 && !self.cancelled.load(Ordering::Acquire) && t0.elapsed() < std::time::Duration::from_secs(60) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        self.src.frame(id, f, t)
    }
    fn audio(&self, id: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.src.audio(id, f, start, frames, rate)
    }
}

/// A shared H.264 + PNG export of frames taking `slow` each, cancelled once 4 frames are written
/// or the render has reached 1.0 s (see [`HeldUntilCancelled`]): every module cancelled and its
/// partial files removed. Returns how long the export took.
fn cancel_both(slow: std::time::Duration) -> std::time::Duration {
    let _one = one();
    let dir = out_dir(if slow.is_zero() { "cancel-fast" } else { "cancel" });
    let (p, cid) = project();
    let s = settings();
    // Both modules are still writing when the cancel comes: the last frames wait for it.
    let (cancelled, reached) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicBool::new(false));
    let src = HeldUntilCancelled { src: Counting(AtomicU64::new(0), slow), cancelled: &cancelled, reached: &reached };
    effectcraft_export::set_stream_workers(2);
    let (h264, png) = (OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::PngSequence));
    let (a, b) = (dir.join("a.mp4").to_string_lossy().to_string(), dir.join("b_[#####].png").to_string_lossy().to_string());
    let jobs = [job(&p, cid, &src, &s, &h264, &a, None), job(&p, cid, &src, &s, &png, &b, None)];
    let t0 = std::time::Instant::now();
    let r = export_many(&jobs, &mut |pr| {
        let stop = pr.done >= 4 || reached.load(Ordering::Acquire);
        if stop {
            cancelled.store(true, Ordering::Release);
        }
        !stop
    });
    let took = t0.elapsed();
    effectcraft_export::set_stream_workers(0);
    assert!(r.iter().all(|r| matches!(r, Err(ExportError::Cancelled))), "{r:?}");
    let left: Vec<_> = std::fs::read_dir(&dir).expect("dir").filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
    assert!(left.is_empty(), "partial files removed: {left:?}");
    took
}

#[test]
fn cancel_stops_and_removes_every_module() {
    cancel_both(std::time::Duration::from_millis(40));
}

/// Frames that take no time: the render reaches the held frames long before
/// the modules have written 4, and the cancel still comes at once (it waited for the hold's 60 s).
#[test]
fn a_render_ahead_of_its_modules_is_still_cancelled_at_once() {
    let took = cancel_both(std::time::Duration::ZERO);
    assert!(took < std::time::Duration::from_secs(20), "{took:?}");
}

#[test]
fn modules_that_differ_in_render_settings_export_one_by_one() {
    let (p, cid) = project();
    let (s, mut half) = (settings(), settings());
    half.resolution = 0.5;
    let om = OutputModule::for_format(OutputFormat::H264);
    let src = Counting::default();
    let jobs = [job(&p, cid, &src, &s, &om, "a.mp4", None), job(&p, cid, &src, &half, &om, "b.mp4", None)];
    assert!(!can_share(&jobs) && !can_share(&jobs[..1]));
}

/// A module that fails while its workers wait for later frames stops taking them at
/// once. It used to stay in the feed, holding the frames it would never write: with more frames
/// in flight than the feed holds (a 4K comp: 7 frames in 1 GiB, a window of 2 per worker), the
/// render waited for room, the other modules for frames, and the item never finished.
#[test]
fn a_module_failing_mid_render_doesnt_stall_the_others() {
    let _one = one();
    let dir = out_dir("stall");
    let frame_bytes = (W * H) as usize * 16;
    effectcraft_export::set_feed_bytes(2 * frame_bytes);
    effectcraft_export::set_stream_workers(4);
    let (tx, rx) = std::sync::mpsc::channel();
    let d = dir.clone();
    std::thread::spawn(move || {
        let (p, cid) = project();
        let s = settings();
        let src = Counting::default();
        let (h264, png) = (OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::PngSequence));
        let good = d.join("good.mp4").to_string_lossy().to_string();
        std::fs::write(d.join("blocker"), b"x").expect("write");
        let bad = d.join("blocker").join("f_[#####].png").to_string_lossy().to_string();
        let jobs = [job(&p, cid, &src, &s, &h264, &good, None), job(&p, cid, &src, &s, &png, &bad, None)];
        let r = export_many(&jobs, &mut |_| true);
        drop(tx.send(r.iter().map(Result::is_ok).collect::<Vec<_>>()));
    });
    let r = rx.recv_timeout(std::time::Duration::from_secs(120));
    effectcraft_export::set_feed_bytes(0);
    effectcraft_export::set_stream_workers(0);
    assert_eq!(r.expect("the shared render finished (it stalled)"), [true, false]);
    let (p, cid) = project();
    let (s, src, h264) = (settings(), Counting::default(), OutputModule::for_format(OutputFormat::H264));
    let alone = dir.join("alone.mp4").to_string_lossy().to_string();
    export(&job(&p, cid, &src, &s, &h264, &alone, None), &mut |_| true).expect("export");
    assert!(std::fs::read(dir.join("good.mp4")).expect("read") == std::fs::read(&alone).expect("read"), "the other module is complete");
}

/// Modules that all write audio only don't share a render (it rendered frames no
/// module took, and its progress stayed at 0).
#[test]
fn audio_only_modules_export_one_by_one() {
    let _one = one(); // `can_share` reads the process-wide overlap switch
    let (p, cid) = project();
    let s = settings();
    let src = Counting::default();
    let (wav, aiff, h264) =
        (OutputModule::for_format(OutputFormat::Wav), OutputModule::for_format(OutputFormat::Aiff), OutputModule::for_format(OutputFormat::H264));
    assert!(!can_share(&[job(&p, cid, &src, &s, &wav, "a.wav", None), job(&p, cid, &src, &s, &aiff, "b.aif", None)]));
    assert!(can_share(&[job(&p, cid, &src, &s, &wav, "a.wav", None), job(&p, cid, &src, &s, &h264, "b.mp4", None)]));
}

/// The shared render's notes (an AI upscale output that fell back to bicubic) are in
/// every module's report, as in its own export; they were lost.
#[test]
fn the_shared_render_s_notes_reach_every_module() {
    let _one = one();
    let (p, cid) = project();
    let s = RenderSettings { ai_upscale: Some(effectcraft_export::render_queue::OutputUpscale { model: "compact".into(), factor: 2 }), ..settings() };
    let src = Counting::default();
    let files: Files = Arc::default();
    let sink = sink(&files);
    let (h264, png) = (OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::PngSequence));
    let fell_back = |r: &Report| r.notes.iter().any(|n| n.text.starts_with("AI upscale output: the model is not available") && !n.warning);
    let alone = export(&job(&p, cid, &src, &s, &h264, "alone.mp4", Some(&*sink)), &mut |_| true).expect("export");
    assert!(fell_back(&alone), "{:?}", alone.notes);
    let jobs = [job(&p, cid, &src, &s, &h264, "a.mp4", Some(&*sink)), job(&p, cid, &src, &s, &png, "b_[#####].png", Some(&*sink))];
    assert!(can_share(&jobs));
    for r in export_many(&jobs, &mut |_| true) {
        let r = r.expect("module");
        assert!(fell_back(&r), "{:?}", r.notes);
    }
}

fn frame(n: u32) -> Arc<Image> {
    Arc::new(Image::new(n, 1))
}

#[test]
fn the_feed_holds_its_bytes_and_lets_the_slowest_module_set_the_pace() {
    let one = frame(4).data.len() * 16;
    let feed = Feed::new(vec![true, true, false], 2 * one);
    let ok = &mut || Ok(());
    feed.push(0, frame(4), ok).expect("push");
    feed.push(1, frame(4), ok).expect("push");
    assert_eq!(feed.bytes(), 2 * one);
    assert!(Arc::ptr_eq(&feed.take(0, 1).expect("take"), &feed.take(1, 1).expect("take")), "one frame for both");
    feed.passed(0, 1);
    assert_eq!((feed.done(), feed.bytes()), (0, 2 * one), "module 2 hasn't written frame 0");
    feed.passed(1, 0);
    assert_eq!((feed.done(), feed.bytes()), (1, one));
    feed.detach(1);
    assert_eq!((feed.done(), feed.bytes()), (2, 0), "a module that stopped holds nothing");
    // A full feed waits (ticking) until a frame is written.
    feed.push(2, frame(4), ok).expect("push");
    feed.push(3, frame(4), ok).expect("push");
    let mut ticks = 0;
    let r = feed.push(4, frame(4), &mut || {
        ticks += 1;
        if ticks == 2 { Err(ExportError::Cancelled) } else { Ok(()) }
    });
    assert!(matches!(r, Err(ExportError::Cancelled)) && ticks == 2, "{r:?}");
    // One frame always fits.
    let small = Feed::new(vec![true], 1);
    small.push(0, frame(8), ok).expect("one frame always fits");
}

/// A module that left the feed to export again on its own (NVENC failed
/// mid-export under Automatic) sets the progress: it steps back and follows the new export, not
/// the other modules' frames (or 100 % while that export still runs).
#[test]
fn a_module_exporting_again_sets_the_progress() {
    let feed = Feed::new(vec![true, true], usize::MAX);
    feed.passed(0, 19);
    feed.passed(1, 19);
    assert_eq!(feed.done(), 20);
    feed.exporting_again(1, 0);
    feed.detach(1);
    assert_eq!(feed.done(), 0, "the progress steps back");
    feed.exporting_again(1, 7);
    feed.passed(0, 47);
    assert_eq!(feed.done(), 7, "the other module is done; this one isn't");
    feed.exporting_again(1, 48);
    assert_eq!(feed.done(), 48);
    let solo = Feed::new(vec![true], usize::MAX);
    solo.push(0, frame(4), &mut || Ok(())).expect("push");
    solo.exporting_again(0, 0);
    solo.detach(0);
    assert_eq!(solo.done(), 0);
    solo.exporting_again(0, 1);
    assert_eq!(solo.done(), 1, "every frame written again");
}

#[test]
fn a_module_waits_for_its_frame_and_stops_on_the_render_s_end() {
    let feed = Arc::new(Feed::new(vec![true], usize::MAX));
    let f = feed.clone();
    let h = std::thread::spawn(move || f.take(0, 0).map(|i| i.width));
    std::thread::sleep(std::time::Duration::from_millis(20));
    feed.push(0, frame(3), &mut || Ok(())).expect("push");
    assert_eq!(h.join().expect("join").expect("frame"), 3);
    feed.end(Err("a frame failed to render".into()));
    assert!(matches!(feed.take(0, 1), Err(ExportError::Encode(e)) if e.contains("failed to render")));
    feed.cancel();
    assert!(matches!(feed.take(0, 0), Err(ExportError::Cancelled)));
    // A cancelled render's end is a cancel for every module, never `Encode("cancelled")` (which
    // kept a module's partial files): the end and the cancel are one step.
    let cancelled = Feed::new(vec![true, true], usize::MAX);
    cancelled.ended(&Err(ExportError::Cancelled));
    assert!((0..2).all(|m| matches!(cancelled.take(m, 0), Err(ExportError::Cancelled))));
    let failed = Feed::new(vec![true], usize::MAX);
    failed.ended(&Err(ExportError::Encode("a frame failed to render".into())));
    assert!(matches!(failed.take(0, 0), Err(ExportError::Encode(e)) if e.contains("failed to render")) && !failed.cancelled());
    let none = Feed::new(vec![false], usize::MAX);
    assert!(none.push(0, frame(1), &mut || Ok(())).is_err(), "no module left: the render stops");
}

/// A heavier 1080p comp (40 solids over the moving footage, 2 s) with an H.264 and a ProRes
/// module, one by one and through one render, three rounds:
/// `cargo test -p effectcraft-export --profile gate --test it fanout::bench_ -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_two_modules_1080p() {
    let _one = one();
    let mut p = Project::default();
    let d = Tick::from_seconds_f64(2.0);
    let mut comp = Comp::new(1920, 1080, FrameRate::new(24, 1), d);
    let footage = Footage {
        path: "take.mp4".into(),
        kind: FootageKind::Video,
        width: 1920,
        height: 1080,
        duration: d,
        has_video: true,
        has_audio: true,
        frame_rate: FrameRate::new(24, 1),
        ..Default::default()
    };
    let fid = p.add_item("take.mp4", Default::default(), None, ItemKind::Footage(footage));
    let l = build::layer(&mut p, &comp, "take", LayerSource::Footage { item: fid }, (1920, 1080), None);
    comp.layers.push(l);
    for k in 0..40u32 {
        let color = [(k % 5) as f32 / 4.0, (k % 3) as f32 / 2.0, (k % 7) as f32 / 6.0];
        let (w, h) = (1920 - k * 40, 1080 - k * 20);
        let sid = p.add_item(&format!("S{k}"), Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("S{k}"), LayerSource::Solid { item: sid }, (w, h), None);
        l.in_point = comp.frame_rate.tick_of((k / 2) as i64);
        comp.layers.insert(0, l);
    }
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let s = settings();
    let modules = [OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::ProRes)];
    let files: Files = Arc::default();
    let sink = sink(&files);
    let src = Counting::default();
    for round in 0..3 {
        let paths: Vec<String> = modules.iter().enumerate().map(|(m, om)| path_of("bench", m, om)).collect();
        let jobs: Vec<Job> = modules.iter().zip(&paths).map(|(om, path)| job(&p, cid, &src, &s, om, path, Some(&*sink))).collect();
        let t = std::time::Instant::now();
        for j in &jobs {
            export(j, &mut |_| true).expect("export");
        }
        let separate = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        assert!(export_many(&jobs, &mut |_| true).iter().all(Result::is_ok));
        let shared = t.elapsed().as_secs_f64();
        println!("round {round}: one by one {separate:.2} s, one render {shared:.2} s ({:.0} %)", 100.0 * shared / separate);
    }
}

/// A feed whose frames count against a ledger of `limit` bytes.
fn charged(limit: u64, render: u64, canvas: u64, work: Vec<u64>) -> (Arc<Feed>, &'static FrameBudget) {
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(limit)));
    let (pixels, attached) = (vec![0; work.len()], vec![true; work.len()]);
    (Arc::new(Feed::new(attached, usize::MAX).charged(FeedCharges { ledger, render, canvas, work, pixels })), ledger)
}

fn waits(f: impl FnOnce() -> bool + Send + 'static) -> std::sync::mpsc::Receiver<bool> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx
}

const NOT_YET: std::time::Duration = std::time::Duration::from_millis(150);
const SOON: std::time::Duration = std::time::Duration::from_secs(30);

#[test]
fn the_feed_s_frames_keep_the_render_s_permit_until_every_module_wrote_them() {
    let (feed, ledger) = charged(1000, 300, 100, vec![0, 0]);
    assert!(feed.admit_render(0));
    assert_eq!(ledger.admitted(), 300, "rendering");
    feed.rendered(0);
    assert_eq!(ledger.admitted(), 100, "made: its canvas");
    feed.push(0, frame(1), &mut || Ok(())).expect("push");
    assert_eq!(ledger.admitted(), 100, "in the feed");
    feed.passed(0, 0);
    assert_eq!(ledger.admitted(), 100, "one module still has to write it");
    feed.passed(1, 0);
    assert_eq!(ledger.admitted(), 0, "it left the feed");
}

#[test]
fn the_render_waits_for_room_then_goes_when_nothing_of_it_is_left() {
    // Below one frame: the first goes at the floor, the next only when the first has left.
    let (feed, ledger) = charged(10, 100, 40, vec![0]);
    assert!(feed.admit_render(0));
    let f = feed.clone();
    let second = waits(move || f.admit_render(1));
    assert!(second.recv_timeout(NOT_YET).is_err(), "frame 0 is rendering");
    feed.rendered(0);
    feed.push(0, frame(1), &mut || Ok(())).expect("push");
    assert!(second.recv_timeout(NOT_YET).is_err(), "frame 0 is in the feed");
    feed.passed(0, 0);
    assert_eq!(second.recv_timeout(SOON), Ok(true), "nothing left: the floor");
    assert_eq!(ledger.admitted(), 100);
    // Out of turn it waits as well, and a stop lets it leave.
    let f = feed.clone();
    let third = waits(move || f.admit_render(5));
    assert!(third.recv_timeout(NOT_YET).is_err());
    feed.stop_render();
    assert_eq!(third.recv_timeout(SOON), Ok(false));
    assert_eq!(ledger.admitted(), 0, "the frame on its way gave its bytes back");
    assert!(feed.push(1, frame(1), &mut || Ok(())).is_err(), "and the feed takes nothing more");
}

#[test]
fn a_module_frame_over_the_budget_goes_when_the_one_before_is_at_the_encoder() {
    let (feed, ledger) = charged(10, 1, 1, vec![100]);
    let first = feed.admit_module(0, 0, 100).expect("not stopped");
    assert_eq!(ledger.admitted(), 100, "over the budget: the floor");
    let f = feed.clone();
    let second = waits(move || f.admit_module(0, 1, 100).is_ok_and(|p| p.is_some()));
    assert!(second.recv_timeout(NOT_YET).is_err(), "frame 0 is on its way to the encoder");
    feed.at_encoder(0, 0);
    assert_eq!(second.recv_timeout(SOON), Ok(true), "beside the encoder");
    drop(first);
    let f = feed.clone();
    let late = waits(move || f.admit_module(0, 5, 100).is_err());
    assert!(late.recv_timeout(NOT_YET).is_err(), "out of turn");
    feed.detach(0);
    assert_eq!(late.recv_timeout(SOON), Ok(true), "a module that stopped: its workers leave");
}

/// The render leaves the floors' bytes free, so a module's frame at its floor stays
/// inside the budget.
#[test]
fn the_render_leaves_the_module_floors_room() {
    let (feed, ledger) = charged(100, 10, 10, vec![50]);
    for k in 0..4 {
        assert!(feed.admit_render(k), "the floors are 10 + 50: room for 4 frames");
    }
    let f = feed.clone();
    let fifth = waits(move || f.admit_render(4));
    assert!(fifth.recv_timeout(NOT_YET).is_err(), "a fifth would eat into the module's floor");
    let module = feed.admit_module(0, 0, 50).expect("not stopped");
    assert_eq!(ledger.peak(), 90);
    drop(module);
    feed.detach(0);
    assert_eq!(fifth.recv_timeout(SOON), Ok(false), "no module is left");
}

/// How many pictures are read at once (`.0`), and at most (`.1`).
#[derive(Default)]
struct Gauge(AtomicU64, AtomicU64, Counting);

impl FootageSource for Gauge {
    fn frame(&self, id: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let now = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        self.1.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(40));
        let r = self.2.frame(id, f, t);
        self.0.fetch_sub(1, Ordering::SeqCst);
        r
    }
    fn audio(&self, id: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.2.audio(id, f, start, frames, rate)
    }
}

/// The budget doesn't throttle a shared render that has room: with room for a few
/// frames it renders several at once (a module's worker waiting in the feed holds nothing), and
/// only below the floors one at a time.
#[test]
fn a_shared_render_with_room_still_renders_frames_at_once() {
    let _one = one();
    effectcraft_export::set_stream_workers(8);
    let (p, cid) = project();
    let s = settings();
    let modules = [OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::ProRes)];
    let most = |limit: u64| {
        let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(limit)));
        let (files, src): (Files, Gauge) = (Arc::default(), Gauge::default());
        let sink = sink(&files);
        let paths: Vec<String> = modules.iter().enumerate().map(|(m, om)| path_of("gauge", m, om)).collect();
        let options = || effectcraft_export::JobOptions { frame_budget: Some(ledger), ..Default::default() };
        let jobs: Vec<Job> =
            modules.iter().zip(&paths).map(|(om, path)| Job { options: options(), ..job(&p, cid, &src, &s, om, path, Some(&*sink)) }).collect();
        assert!(export_many(&jobs, &mut |_| true).iter().all(Result::is_ok));
        assert_eq!(ledger.admitted(), 0);
        src.1.load(Ordering::SeqCst)
    };
    let canvas = u64::from(W * H) * 16;
    // The floors: a frame's 3 canvases, and each module's copy beside 2 lots of pixels at 16-bit.
    let floors = canvas * (3 + 2 + 2);
    let roomy = most(u64::MAX / 2);
    let room_for_four = most(floors + canvas * 3 * 4);
    let none = most(canvas);
    effectcraft_export::set_stream_workers(0);
    assert!(roomy >= 4, "no budget to speak of: {roomy} at once");
    assert!(room_for_four >= 2, "room for four frames: {room_for_four} at once");
    assert_eq!(none, 1, "below the floors: one at a time");
}

/// A frame that panics stops the render's workers waiting for room (the stream joins
/// them before it returns), and every module fails instead of the item wedging.
#[test]
fn a_panicking_frame_stops_a_shared_render_waiting_for_room() {
    struct Panics;
    impl FootageSource for Panics {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            panic!("the frame panics");
        }
    }
    let _one = one();
    effectcraft_export::set_stream_workers(8);
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(1)));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (p, cid) = project();
        let s = settings();
        let (files, src): (Files, Panics) = (Arc::default(), Panics);
        let sink = sink(&files);
        let modules = [OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::ProRes)];
        let paths: Vec<String> = modules.iter().enumerate().map(|(m, om)| path_of("panic", m, om)).collect();
        let options = || effectcraft_export::JobOptions { frame_budget: Some(ledger), ..Default::default() };
        let jobs: Vec<Job> =
            modules.iter().zip(&paths).map(|(om, path)| Job { options: options(), ..job(&p, cid, &src, &s, om, path, Some(&*sink)) }).collect();
        drop(tx.send(export_many(&jobs, &mut |_| true).iter().map(Result::is_ok).collect::<Vec<_>>()));
    });
    let r = rx.recv_timeout(std::time::Duration::from_secs(120));
    effectcraft_export::set_stream_workers(0);
    assert_eq!(r.expect("the shared render finished (it wedged)"), [false, false]);
    assert_eq!(ledger.admitted(), 0, "every frame's bytes went back");
}

/// `jobs` over `src` with one tiny ledger, through one render, on a thread of
/// its own (a wedge fails here instead of hanging the gate): whether each module finished. A panic
/// that leaves `export_many` counts as nothing finished.
fn wedge_checked(
    name: &'static str,
    modules: Vec<OutputModule>,
    src: impl FootageSource + 'static,
    sink: Box<Sink>,
    mut progress: impl FnMut(&effectcraft_export::Progress) -> bool + Send + 'static,
) -> Vec<bool> {
    let _one = one();
    effectcraft_export::set_stream_workers(8);
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(1)));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (p, cid) = project();
        let s = settings();
        let paths: Vec<String> = modules.iter().enumerate().map(|(m, om)| path_of(name, m, om)).collect();
        let options = || effectcraft_export::JobOptions { frame_budget: Some(ledger), ..Default::default() };
        let jobs: Vec<Job> =
            modules.iter().zip(&paths).map(|(om, path)| Job { options: options(), ..job(&p, cid, &src, &s, om, path, Some(&*sink)) }).collect();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| export_many(&jobs, &mut progress)));
        drop(tx.send(r.map_or_else(|_| vec![false; jobs.len()], |r| r.iter().map(Result::is_ok).collect::<Vec<_>>())));
    });
    let r = rx.recv_timeout(std::time::Duration::from_secs(60));
    effectcraft_export::set_stream_workers(0);
    let r = r.expect("the shared render finished (it wedged)");
    assert_eq!(ledger.admitted(), 0, "every frame's bytes went back");
    r
}

/// A module that panics before its first frame (its loudness pass reads the
/// audio) never told the feed: its frames stayed in, and the render and the other module waited for
/// ever. It fails alone.
#[test]
fn a_module_panicking_before_its_frames_stops_only_itself() {
    #[derive(Default)]
    struct AudioPanics(Counting);
    impl FootageSource for AudioPanics {
        fn frame(&self, id: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            self.0.frame(id, f, t)
        }
        fn audio(&self, _: ItemId, _: &Footage, _: Tick, _: usize, _: u32) -> Option<Vec<f32>> {
            panic!("the audio panics");
        }
    }
    let mut normalised = OutputModule::for_format(OutputFormat::H264);
    normalised.audio = AudioOutput::On;
    normalised.loudness = LoudnessNorm { mode: LoudnessMode::Target(-16.0), ..LoudnessNorm::default() };
    let mut silent = OutputModule::for_format(OutputFormat::ProRes);
    silent.audio = AudioOutput::Off;
    let r = wedge_checked("before", vec![normalised, silent], AudioPanics::default(), sink(&Files::default()), |_| true);
    assert_eq!(r, [false, true]);
}

/// The module path of the guards: a module whose worker panics in a frame
/// (a sequence writes its files there) stops only itself; its other workers, waiting in the feed,
/// leave.
#[test]
fn a_module_panicking_in_a_frame_stops_only_itself() {
    let files = Files::default();
    let store = sink(&files);
    let panicky: Box<Sink> = Box::new(move |path: &str, data: Vec<u8>| {
        assert!(!path.contains("00003"), "the disk panics");
        store(path, data);
    });
    let modules = vec![OutputModule::for_format(OutputFormat::PngSequence), OutputModule::for_format(OutputFormat::H264)];
    assert_eq!(wedge_checked("in_frame", modules, Counting::default(), panicky, |_| true), [false, true]);
}

/// The progress callback panics, on the render's thread: at its first call
/// (before any frame: the modules waited for a render that was gone) and in the stream's consumer
/// (caught there, so the render's workers waiting for room were never told, and the stream joins
/// them). Every module fails and nothing wedges.
#[test]
fn a_panicking_progress_callback_stops_a_shared_render_waiting_for_room() {
    for at in [0, 2] {
        let modules = vec![OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::ProRes)];
        let mut calls = 0;
        let progress = move |_: &effectcraft_export::Progress| {
            calls += 1;
            assert!(calls != at + 1, "the callback panics");
            true
        };
        let slow = Counting(AtomicU64::new(0), std::time::Duration::from_millis(60));
        assert_eq!(wedge_checked("callback", modules, slow, sink(&Files::default()), progress), [false, false], "at call {at}");
    }
}

/// `share_blocker` names the clause that stops a shared render, so a failing `can_share`
/// says why: with render overlap switched off by another test it said nothing.
#[test]
fn share_blocker_names_the_clause_that_stops_a_shared_render() {
    let _one = one();
    let (p, cid) = project();
    let s = settings();
    let src = Counting::default();
    let (h264, png, wav) =
        (OutputModule::for_format(OutputFormat::H264), OutputModule::for_format(OutputFormat::PngSequence), OutputModule::for_format(OutputFormat::Wav));
    let a = job(&p, cid, &src, &s, &h264, "a.mp4", None);
    let b = job(&p, cid, &src, &s, &png, "b_[#####].png", None);
    let w2 = job(&p, cid, &src, &s, &wav, "c.wav", None);
    assert_eq!(effectcraft_export::share_blocker(&[]), Some("no jobs"));
    assert_eq!(effectcraft_export::share_blocker(std::slice::from_ref(&a)), Some("fewer than two jobs"));
    let w1 = job(&p, cid, &src, &s, &wav, "d.wav", None);
    assert_eq!(effectcraft_export::share_blocker(&[w1, w2]), Some("only audio-only modules"));
    let both = [a, b];
    assert_eq!(effectcraft_export::share_blocker(&both), None);
    assert!(can_share(&both));
    set_render_overlap(false);
    let blocked = effectcraft_export::share_blocker(&both);
    let shared = can_share(&both);
    set_render_overlap(true);
    assert_eq!(blocked, Some("render overlap is off"));
    assert!(!shared);
    let other = RenderSettings { skip_existing: !s.skip_existing, ..settings() };
    let (x, y) = (job(&p, cid, &src, &s, &h264, "e.mp4", None), job(&p, cid, &src, &other, &h264, "f.mp4", None));
    assert_eq!(effectcraft_export::share_blocker(&[x, y]), Some("different Render Settings or nested switches"));
}
