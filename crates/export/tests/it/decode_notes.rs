//! An export's notes (footage that failed to decode, which compositor rendered
//! it), a sequence's lead-in kept in the export, and WAV / AIFF sizes refused before rendering.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use effectcraft_effects::Buf;
use effectcraft_export::render_queue::{AudioFormat, AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{ExportError, Job, Note, Report, Sink, export};
use effectcraft_project::edit_sequence::{ClipMeta, EditLayout};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_render::{Accelerator, FootageSource, FxStep, Image, NoFootage, Renderer};
use effectcraft_time::{FrameRate, Tick};

fn fps() -> FrameRate {
    FrameRate::new(10, 1)
}

/// A movie whose frames `bad` don't decode (`None`), red otherwise; its audio is a constant 0.25,
/// or fails when `bad_audio`.
struct Flaky {
    bad: std::ops::RangeInclusive<i64>,
    bad_audio: bool,
}

impl Flaky {
    /// Every frame and all the audio decode.
    fn healthy() -> Flaky {
        Flaky { bad: i64::MIN..=i64::MIN, bad_audio: false }
    }
}

impl FootageSource for Flaky {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        if self.bad.contains(&f.frame_rate.frame_at(t)) {
            return None;
        }
        Some(Arc::new(Image::filled(f.width, f.height, [1.0, 0.0, 0.0, 1.0])))
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        (!self.bad_audio).then(|| vec![0.25; frames * 2])
    }
}

fn movie(p: &mut Project, name: &str, seconds: f64) -> ItemId {
    let f = Footage {
        path: name.into(),
        kind: FootageKind::Video,
        width: 32,
        height: 24,
        frame_rate: fps(),
        duration: Tick::from_seconds_f64(seconds),
        has_video: true,
        has_audio: true,
        ..Default::default()
    };
    p.add_item(name, Default::default(), None, ItemKind::Footage(f))
}

/// A 2 s comp (blue background) with `clip.mp4` over its whole length.
fn movie_comp() -> (Project, ItemId) {
    let (p, cid, _) = movie_comp_with_item();
    (p, cid)
}

/// [`movie_comp`] and the footage item.
fn movie_comp_with_item() -> (Project, ItemId, ItemId) {
    let mut p = Project::default();
    let item = movie(&mut p, "clip.mp4", 2.0);
    let mut comp = Comp::new(32, 24, fps(), Tick::from_seconds_f64(2.0));
    comp.background = [0.0, 0.0, 1.0];
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item }, (32, 24), Some(Tick::from_seconds_f64(2.0)));
    comp.layers.push(l);
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    (p, cid, item)
}

/// Export to memory: the report (or error) and the files by name.
fn run(
    p: &Project,
    cid: ItemId,
    footage: &dyn FootageSource,
    accel: Option<&dyn Accelerator>,
    om: &OutputModule,
    path: &str,
) -> (Result<Report, ExportError>, BTreeMap<String, Vec<u8>>) {
    run_with(p, cid, footage, accel, om, path, Default::default())
}

/// [`run`] with the job's options (a queue item's compositor).
fn run_with(
    p: &Project,
    cid: ItemId,
    footage: &dyn FootageSource,
    accel: Option<&dyn Accelerator>,
    om: &OutputModule,
    path: &str,
    options: effectcraft_export::JobOptions,
) -> (Result<Report, ExportError>, BTreeMap<String, Vec<u8>>) {
    let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let files: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Default::default();
    let into = files.clone();
    let sink: Box<Sink> = Box::new(move |name: &str, bytes: Vec<u8>| {
        into.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), bytes);
    });
    let job =
        Job { project: p, footage, expr: None, accel, comp: cid, settings: &settings, output: om, path, sink: Some(&*sink), options, nested_switches: true };
    let r = export(&job, &mut |_| true);
    let files = files.lock().unwrap_or_else(|e| e.into_inner()).clone();
    (r, files)
}

/// The notes' texts.
fn texts(r: &Report) -> Vec<&str> {
    r.notes.iter().map(|n: &Note| n.text.as_str()).collect()
}

fn png_sequence() -> OutputModule {
    let mut om = OutputModule::for_format(OutputFormat::PngSequence);
    om.audio = AudioOutput::Off;
    om
}

/// The centre pixel of a PNG.
fn centre(bytes: &[u8]) -> [u8; 4] {
    let img = image::load_from_memory(bytes).expect("png").to_rgba8();
    img.get_pixel(img.width() / 2, img.height() / 2).0
}

fn wav_samples(bytes: &[u8]) -> Vec<f32> {
    // 32-bit float stereo: the 44-byte header, then the samples.
    bytes.get(44..).unwrap_or_default().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

#[test]
fn failed_frames_are_noted_and_every_frame_is_written() {
    let (p, cid) = movie_comp();
    let src = Flaky { bad: 5..=9, bad_audio: false };
    let (r, files) = run(&p, cid, &src, None, &png_sequence(), "/notes/f_[#####].png");
    let r = r.expect("a decode failure doesn't stop the export");
    assert_eq!(texts(&r), ["5 frames of clip.mp4 failed to decode and rendered without it", "Rendered on the CPU"]);
    assert!(r.notes[0].warning, "a decode failure is a warning");
    assert_eq!(files.len(), 20, "every frame is written");
    let frames: Vec<[u8; 4]> = files.values().map(|b| centre(b)).collect();
    for (k, px) in frames.iter().enumerate() {
        let red = (5..=9).contains(&k);
        if red {
            assert!(px[2] > 200 && px[0] < 50, "frame {k} has no picture: the background ({px:?})");
        } else {
            assert!(px[0] > 200 && px[2] < 50, "frame {k} shows the clip ({px:?})");
        }
    }
}

#[test]
fn failed_audio_is_noted() {
    let (p, cid) = movie_comp();
    let src = Flaky { bad_audio: true, ..Flaky::healthy() };
    let mut om = OutputModule::for_format(OutputFormat::Wav);
    (om.audio_sample_rate, om.audio_channels, om.audio_format) = (48_000, 2, AudioFormat::F32);
    let (r, files) = run(&p, cid, &src, None, &om, "/notes/a.wav");
    let r = r.expect("export");
    assert_eq!(texts(&r), ["2 s of audio of clip.mp4 failed to decode and is silent", "Rendered on the CPU"]);
    assert!(r.notes[0].warning);
    let s = wav_samples(files.values().next().expect("the wav"));
    assert_eq!(s.len(), 2 * 48_000 * 2);
    assert!(s.iter().all(|v| *v == 0.0), "the failed audio is silent");
}

#[test]
fn missing_footage_is_not_a_decode_failure() {
    let (mut p, cid, item) = movie_comp_with_item();
    if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
        f.missing = true;
    }
    let (r, _) = run(&p, cid, &NoFootage, None, &png_sequence(), "/missing/f_[#####].png");
    let r = r.expect("export");
    assert_eq!(texts(&r), ["Rendered on the CPU"], "missing footage keeps its own state");
    assert!(r.notes.iter().all(|n| !n.warning));
}

#[test]
fn a_clean_export_says_it_rendered_on_the_cpu() {
    let (p, cid) = movie_comp();
    let src = Flaky::healthy();
    let (r, files) = run(&p, cid, &src, None, &png_sequence(), "/clean/f_[#####].png");
    let r = r.expect("export");
    assert_eq!(texts(&r), ["Rendered on the CPU"]);
    assert!(r.notes.iter().all(|n| !n.warning), "the compositor note is not a warning");
    assert_eq!(files.len(), 20);
}

/// A GPU compositor stand-in that declines every frame (the CPU renders them).
struct NamedAccel;

impl Accelerator for NamedAccel {
    fn name(&self) -> String {
        "Test Adapter (Direct3D 12)".into()
    }
    fn comp_frame(&self, _: &Renderer, _: ItemId, _: Tick) -> Option<Image> {
        None
    }
    fn supports_effect(&self, _: &str) -> bool {
        false
    }
    fn effects(&self, _: &[FxStep], _: &Buf, _: Option<f32>) -> Option<Buf> {
        None
    }
}

#[test]
fn the_gpu_note_names_the_accelerator() {
    let (mut p, cid) = movie_comp();
    let src = Flaky::healthy();
    p.settings.gpu_acceleration = true;
    let (r, _) = run(&p, cid, &src, Some(&NamedAccel), &png_sequence(), "/gpu/f_[#####].png");
    let r = r.expect("export");
    // upstream's per-job compositor choice measures both: an accelerator
    // that declines every frame loses, and the note says what rendered the frames.
    assert_eq!(texts(&r), ["Rendered on the CPU"]);
    assert!(r.notes.iter().all(|n| !n.warning));
    // Software Only: the same accelerator is there but the job renders on the CPU.
    p.settings.gpu_acceleration = false;
    let (r, _) = run(&p, cid, &src, Some(&NamedAccel), &png_sequence(), "/cpu/f_[#####].png");
    assert_eq!(texts(&r.expect("export")), ["Rendered on the CPU"]);
}

/// A GPU compositor stand-in that renders every frame (black).
struct RenderingAccel;

impl Accelerator for RenderingAccel {
    fn name(&self) -> String {
        "Test Adapter (Direct3D 12)".into()
    }
    fn comp_frame(&self, r: &Renderer, comp: ItemId, _: Tick) -> Option<Image> {
        let c = r.project.comp(comp)?;
        Some(Image::new(c.width, c.height))
    }
    fn supports_effect(&self, _: &str) -> bool {
        false
    }
    fn effects(&self, _: &[FxStep], _: &Buf, _: Option<f32>) -> Option<Buf> {
        None
    }
}

/// A job that renders on the GPU (the queue item chose it)
/// says so, naming the adapter: the note the declining accelerator above no longer reaches.
#[test]
fn a_gpu_rendered_export_names_the_accelerator() {
    let (mut p, cid) = movie_comp();
    let src = Flaky::healthy();
    p.settings.gpu_acceleration = true;
    let chosen = Mutex::new(Some(effectcraft_render::Backend::Gpu));
    let options = effectcraft_export::JobOptions { renderer: Some(&chosen), ..Default::default() };
    let (r, files) = run_with(&p, cid, &src, Some(&RenderingAccel), &png_sequence(), "/gpu-rendered/f_[#####].png", options);
    let r = r.expect("export");
    assert_eq!(texts(&r), ["Rendered on the GPU (Test Adapter (Direct3D 12))"]);
    assert!(r.notes.iter().all(|n| !n.warning));
    assert_eq!(files.len(), 20);
}

/// A 5 s sequence (blue background) whose only clip, `clip.mp4`, runs from 2 s to 4 s.
fn lead_in_sequence() -> (Project, ItemId) {
    let mut p = Project::default();
    let item = movie(&mut p, "clip.mp4", 2.0);
    let mut comp = Comp::new(32, 24, fps(), Tick::from_seconds_f64(5.0));
    comp.background = [0.0, 0.0, 1.0];
    comp.edit = Some(EditLayout::default());
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item }, (32, 24), Some(Tick::from_seconds_f64(2.0)));
    l.start_time = Tick::from_seconds_f64(2.0);
    l.in_point = Tick::from_seconds_f64(2.0);
    l.out_point = Tick::from_seconds_f64(4.0);
    l.clip = Some(ClipMeta { video: Some(0), audio: Some(0), ..ClipMeta::default() });
    comp.layers.push(l);
    let cid = p.add_item("Sequence", Default::default(), None, ItemKind::Comp(comp.into()));
    (p, cid)
}

#[test]
fn sequence_export_keeps_the_lead_in() {
    // The export starts at 0, not at the first clip; the end stops at the
    // last clip.
    let (p, cid) = lead_in_sequence();
    let src = Flaky::healthy();
    let (r, files) = run(&p, cid, &src, None, &png_sequence(), "/lead/f_[#####].png");
    r.expect("export");
    assert_eq!(files.len(), 40, "0 s to the last clip's end (4 s) at 10 fps");
    assert!(files.keys().next().is_some_and(|k| k.ends_with("00000.png")), "the first file is frame 0: {:?}", files.keys().next());
    for (k, bytes) in files.values().enumerate() {
        let px = centre(bytes);
        if k < 20 {
            assert!(px[2] > 200 && px[0] < 50, "lead-in frame {k} is the comp background ({px:?})");
        } else {
            assert!(px[0] > 200 && px[2] < 50, "frame {k} shows the clip ({px:?})");
        }
    }
    let mut om = OutputModule::for_format(OutputFormat::Wav);
    (om.audio_sample_rate, om.audio_channels, om.audio_format) = (48_000, 2, AudioFormat::F32);
    let (r, files) = run(&p, cid, &src, None, &om, "/lead/a.wav");
    r.expect("export");
    let s = wav_samples(files.values().next().expect("the wav"));
    assert_eq!(s.len(), 4 * 48_000 * 2, "the sound has the lead-in too");
    assert!(s[..2 * 48_000 * 2].iter().all(|v| *v == 0.0), "the lead-in is silent");
    let mid = 3 * 48_000 * 2;
    assert!((s[mid] - 0.25).abs() < 1e-6, "the clip's sound at 3 s ({})", s[mid]);
}

#[test]
fn oversized_wav_is_refused() {
    // 192 kHz, 32-bit float stereo is 1.5 MB a second: an hour is about 5.5 GB.
    let mut p = Project::default();
    let comp = Comp::new(4, 4, FrameRate::new(1, 1), Tick::from_seconds_f64(3600.0));
    let cid = p.add_item("Long", Default::default(), None, ItemKind::Comp(comp.into()));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/decode_notes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    for (name, format) in [("long.wav", OutputFormat::Wav), ("long.aiff", OutputFormat::Aiff)] {
        let mut om = OutputModule::for_format(format);
        (om.audio_sample_rate, om.audio_channels, om.audio_format) = (192_000, 2, AudioFormat::F32);
        let path = dir.join(name).to_string_lossy().to_string();
        let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
        let job = Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &settings,
            output: &om,
            path: &path,
            sink: None,
            options: Default::default(),
            nested_switches: true,
        };
        let mut furthest = 0;
        let t = std::time::Instant::now();
        let r = export(&job, &mut |pr| {
            furthest = furthest.max(pr.done);
            true
        });
        match r {
            Err(ExportError::Unsupported(m)) => assert!(m.contains("can't be larger than 4 GB"), "{name}: {m}"),
            other => panic!("{name}: expected the size to be refused, got {other:?}"),
        }
        assert_eq!(furthest, 0, "{name}: nothing was mixed");
        assert!(t.elapsed().as_secs_f64() < 5.0, "{name}: refused at once");
        assert!(!Path::new(&path).exists(), "{name}: no file was created");
    }
}
