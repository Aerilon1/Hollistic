//! Markers as MP4 / MOV chapters (`udta/chpl`), end to end through `export`: the
//! file still opens with the app's own MP4 reader and holds the same frames as without chapters,
//! and a small parser here finds the chapter list.

use std::sync::{Arc, Mutex};

use craft_media::isobmff::TrackKind;
use effectcraft_color::Label;
use effectcraft_export::render_queue::{ChapterMode, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, Sink, export};
use effectcraft_media::MediaPool;
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Marker, Project, Solid, build};
use effectcraft_time::{FrameRate, Tick};

const FRAMES: u64 = 20;

fn sec(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn marker(t: f64, chapter: &str, comment: &str) -> Marker {
    Marker {
        time: sec(t),
        duration: Tick::ZERO,
        comment: comment.into(),
        label: Default::default(),
        chapter: chapter.into(),
        url: String::new(),
        protected: false,
        frame_target: String::new(),
        cue_point: None,
    }
}

/// A 2 s, 10 fps composition holding a solid, with `markers` and a work area of `work`.
fn project(markers: Vec<Marker>, work: (f64, f64)) -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(32, 32, FrameRate::new(10, 1), sec(FRAMES as f64 / 10.0));
    comp.background = [0.1, 0.3, 0.6];
    let sid = p.add_item("Red", Label::Red, None, ItemKind::Solid(Solid { color: [0.9, 0.2, 0.1], width: 16, height: 16, pixel_aspect: 1.0 }));
    let l = build::layer(&mut p, &comp, "Red", LayerSource::Solid { item: sid }, (16, 16), None);
    comp.layers.push(l);
    comp.markers = markers;
    comp.work_area = (sec(work.0), sec(work.1));
    let cid = p.add_item("Comp 1", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn module(format: OutputFormat, mode: ChapterMode) -> OutputModule {
    OutputModule { chapters: mode, ..OutputModule::for_format(format) }
}

/// Export to memory; the file's bytes.
fn run(p: &Project, cid: ItemId, om: &OutputModule, span: TimeSpan) -> Vec<u8> {
    let got: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Arc::default();
    let into = Arc::clone(&got);
    let sink: Box<Sink> = Box::new(move |path: &str, data: Vec<u8>| into.lock().expect("lock").push((path.to_owned(), data)));
    let footage = MediaPool::default();
    let s = RenderSettings { time_span: span, ..Default::default() };
    let job = Job {
        project: p,
        footage: &footage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path: "chapters_test.out",
        sink: Some(&*sink),
        options: Default::default(),
        nested_switches: true,
    };
    export(&job, &mut |_| true).expect("export");
    let mut files = std::mem::take(&mut *got.lock().expect("lock"));
    assert_eq!(files.len(), 1);
    files.remove(0).1
}

type Boxes<'a> = Vec<([u8; 4], &'a [u8])>;

fn boxes(b: &[u8]) -> Boxes<'_> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 8 <= b.len() {
        let size = u32::from_be_bytes(b[i..i + 4].try_into().expect("4")) as usize;
        assert!(size >= 8 && i + size <= b.len(), "box at {i} runs out of bounds");
        out.push((b[i + 4..i + 8].try_into().expect("4"), &b[i + 8..i + size]));
        i += size;
    }
    assert_eq!(i, b.len(), "trailing bytes");
    out
}

/// The (start in 100 ns, title) list of every `chpl` box under `moov/udta`, by walking boxes.
fn chapters_of(bytes: &[u8]) -> Vec<Vec<(u64, String)>> {
    let mut found = Vec::new();
    for (k, moov) in boxes(bytes) {
        if &k != b"moov" {
            continue;
        }
        for (k, udta) in boxes(moov) {
            if &k != b"udta" {
                continue;
            }
            for (k, chpl) in boxes(udta) {
                if &k != b"chpl" {
                    continue;
                }
                assert_eq!(chpl[0], 1, "version 1");
                let n = chpl[8] as usize;
                let mut i = 9;
                let mut list = Vec::new();
                for _ in 0..n {
                    let start = u64::from_be_bytes(chpl[i..i + 8].try_into().expect("8"));
                    let len = chpl[i + 8] as usize;
                    list.push((start, String::from_utf8(chpl[i + 9..i + 9 + len].to_vec()).expect("utf-8")));
                    i += 9 + len;
                }
                assert_eq!(i, chpl.len());
                found.push(list);
            }
        }
    }
    found
}

/// The video track's samples, as stored.
fn video_samples(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mov = craft_media::isobmff::open(bytes).expect("demux");
    let t = mov.tracks.iter().find(|t| t.kind == TrackKind::Video).expect("video track");
    t.samples.iter().map(|s| bytes[s.offset as usize..][..s.size as usize].to_vec()).collect()
}

fn three() -> Vec<Marker> {
    vec![marker(0.0, "Intro", ""), marker(0.5, "Middle", "note"), marker(1.5, "Outro", "")]
}

fn titled(list: &[(u64, &str)]) -> Vec<Vec<(u64, String)>> {
    vec![list.iter().map(|(t, s)| (*t, (*s).to_owned())).collect()]
}

#[test]
fn three_chapter_markers_are_written_and_the_movie_is_unchanged() {
    let (p, cid) = project(three(), (0.0, 2.0));
    let with = run(&p, cid, &module(OutputFormat::H264, ChapterMode::ChapterMarkers), TimeSpan::LengthOfComp);
    let without = run(&p, cid, &module(OutputFormat::H264, ChapterMode::Off), TimeSpan::LengthOfComp);
    assert_eq!(chapters_of(&with), titled(&[(0, "Intro"), (5_000_000, "Middle"), (15_000_000, "Outro")]));
    // Off writes none, and the chaptered file holds the same frames.
    assert!(chapters_of(&without).is_empty());
    assert!(with.len() > without.len());
    assert_eq!(video_samples(&with), video_samples(&without));
    assert_eq!(video_samples(&with).len() as u64, FRAMES);
}

#[test]
fn all_markers_uses_the_comment_or_a_numbered_title() {
    let (p, cid) = project(vec![marker(0.0, "", "Opening"), marker(1.0, "", "")], (0.0, 2.0));
    let om = module(OutputFormat::H264, ChapterMode::AllMarkers);
    assert_eq!(chapters_of(&run(&p, cid, &om, TimeSpan::LengthOfComp)), titled(&[(0, "Opening"), (10_000_000, "Chapter 2")]));
    // The default mode skips markers without a chapter name: no chapters at all.
    let om = module(OutputFormat::H264, ChapterMode::ChapterMarkers);
    assert!(chapters_of(&run(&p, cid, &om, TimeSpan::LengthOfComp)).is_empty());
}

#[test]
fn a_marker_before_the_start_is_dropped_and_times_follow_the_work_area() {
    let (p, cid) = project(three(), (1.0, 2.0));
    let om = module(OutputFormat::H264, ChapterMode::ChapterMarkers);
    // "Intro" and "Middle" come before 1.0 s; "Outro" is 0.5 s in, so a chapter is added at 0.
    assert_eq!(chapters_of(&run(&p, cid, &om, TimeSpan::WorkArea)), titled(&[(0, "Start"), (5_000_000, "Outro")]));
}

#[test]
fn long_titles_are_cut_at_a_character_boundary() {
    let long = "é".repeat(200); // 400 bytes
    let (p, cid) = project(vec![marker(0.0, &long, "")], (0.0, 2.0));
    let om = module(OutputFormat::H264, ChapterMode::ChapterMarkers);
    let found = chapters_of(&run(&p, cid, &om, TimeSpan::LengthOfComp));
    let title = &found[0][0].1;
    assert_eq!(title.len(), 254);
    assert!(title.chars().all(|c| c == 'é'));
}

#[test]
fn quicktime_movies_get_chapters_too() {
    let (p, cid) = project(three(), (0.0, 2.0));
    for format in [OutputFormat::ProRes, OutputFormat::Uncompressed] {
        let with = run(&p, cid, &module(format, ChapterMode::ChapterMarkers), TimeSpan::LengthOfComp);
        let without = run(&p, cid, &module(format, ChapterMode::Off), TimeSpan::LengthOfComp);
        assert_eq!(chapters_of(&with).len(), 1, "{format:?}");
        assert_eq!(video_samples(&with), video_samples(&without), "{format:?}");
    }
}

/// An export to a real file gets its chapters too (the file used to be
/// opened write-only, so reading its boxes back failed and every file export lost its chapters;
/// the tests above all go through a sink).
#[test]
fn a_file_export_gets_its_chapters() {
    let (p, cid) = project(three(), (0.0, 2.0));
    let dir = std::env::temp_dir().join(format!("ec-1790-chapters-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("chapters.mp4");
    let path_s = path.to_string_lossy().to_string();
    let footage = MediaPool::default();
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = module(OutputFormat::H264, ChapterMode::ChapterMarkers);
    let job = Job {
        project: &p,
        footage: &footage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path_s,
        sink: None,
        options: Default::default(),
        nested_switches: true,
    };
    let report = export(&job, &mut |_| true).expect("export");
    let bytes = std::fs::read(&path).expect("read the export");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(report.notes.iter().all(|n| !n.text.contains("chapters")), "{:?}", report.notes);
    assert_eq!(chapters_of(&bytes), titled(&[(0, "Intro"), (5_000_000, "Middle"), (15_000_000, "Outro")]));
    assert_eq!(video_samples(&bytes).len() as u64, FRAMES);
}

#[test]
fn formats_without_chapters_write_none() {
    let (p, cid) = project(three(), (0.0, 2.0));
    // An animated GIF has no place for them; the export still succeeds.
    let gif = run(&p, cid, &module(OutputFormat::Gif, ChapterMode::ChapterMarkers), TimeSpan::LengthOfComp);
    assert!(gif.starts_with(b"GIF8"));
}
