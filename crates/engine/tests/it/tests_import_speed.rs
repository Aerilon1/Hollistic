//! Import speed: the Project panel's footage thumbnail is decoded small, through
//! the footage source's thumbnail path, not at full size through the playback path.

use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::time::{FrameRate, Tick};
use serde_json::json;

/// A 1920 × 1080 movie whose frames are a horizontal ramp; records which path decoded them.
#[derive(Default)]
struct Movie {
    full: Mutex<u32>,
    thumbs: Mutex<Vec<u32>>,
    /// `thumbnail_at` declines (a source without a small path).
    no_thumbs: bool,
}

fn ramp(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = x as f32 / w.max(1) as f32;
            img.data[(y * w + x) as usize] = [v, 0.5, 1.0 - v, 1.0];
        }
    }
    img
}

impl effectcraft_engine::Importer for Movie {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: 1920,
            height: 1080,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

impl FootageSource for Movie {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        *self.full.lock().unwrap() += 1;
        Some(Arc::new(ramp(f.width, f.height)))
    }

    fn thumbnail_at(&self, _: ItemId, f: &Footage, _: Tick, max_side: u32) -> Option<Arc<Image>> {
        if self.no_thumbs {
            return None;
        }
        self.thumbs.lock().unwrap().push(max_side);
        let s = max_side as f64 / f.width.max(f.height) as f64;
        Some(Arc::new(ramp((f.width as f64 * s).round() as u32, (f.height as f64 * s).round() as u32)))
    }
}

fn imported(m: Arc<Movie>) -> (Session, ItemId) {
    let mut s = Session { footage: m.clone(), importer: Some(m), ..Default::default() };
    let id = s.execute("file.import", json!({"paths": ["/m/take.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    (s, ItemId(id))
}

#[test]
fn the_project_thumbnail_of_a_movie_is_decoded_small_off_the_playback_path() {
    let m = Arc::new(Movie::default());
    let (s, item) = imported(m.clone());
    let (w, h, px) = s.thumbnail_job(item, Tick::ZERO, 192).expect("a movie has a thumbnail")().expect("its frame");
    assert_eq!((w, h), (192, 108), "fits 192 px, aspect kept");
    assert_eq!(px.len(), (w * h * 4) as usize);
    assert_eq!(*m.thumbs.lock().unwrap(), [192], "one small decode at the thumbnail's size");
    assert_eq!(*m.full.lock().unwrap(), 0, "no full-size frame through the playback path");
    // The same picture as the full frame point-sampled (the old path), within the ramp's step.
    let full = ramp(1920, 1080).to_rgba8();
    let x = 100u32;
    let small = px[(x * 4) as usize];
    let old = full[((x * 10) * 4) as usize];
    assert!(small.abs_diff(old) <= 2, "{small} vs {old}");
}

#[test]
fn a_source_without_a_small_path_falls_back_to_the_full_frame() {
    let m = Arc::new(Movie { no_thumbs: true, ..Default::default() });
    let (s, item) = imported(m.clone());
    let (w, h, _) = s.thumbnail_job(item, Tick::ZERO, 192).expect("a movie has a thumbnail")().expect("its frame");
    assert_eq!((w, h), (192, 108), "point-sampled to fit, as before");
    assert_eq!(*m.full.lock().unwrap(), 1);
}

/// The pool size of a background import's probes (`cmd::file::PROBE_THREADS`).
const PROBE_THREADS: usize = 4;

/// Probes that take longer for earlier files (so a pool finishes them out of order), fail on
/// `.xyz`, and record how many run at once and how many started.
#[derive(Default)]
struct Slow {
    running: std::sync::atomic::AtomicUsize,
    most: std::sync::atomic::AtomicUsize,
    started: std::sync::atomic::AtomicUsize,
    /// Milliseconds each probe takes when set (else by the file's number).
    each_ms: Option<u64>,
}

impl effectcraft_engine::Importer for Slow {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        use std::sync::atomic::Ordering::SeqCst;
        self.started.fetch_add(1, SeqCst);
        let now = self.running.fetch_add(1, SeqCst) + 1;
        self.most.fetch_max(now, SeqCst);
        let n: u64 = path.trim_start_matches("/m/clip").split('.').next().and_then(|d| d.parse().ok()).unwrap_or(0);
        std::thread::sleep(std::time::Duration::from_millis(self.each_ms.unwrap_or(40u64.saturating_sub(n * 3))));
        self.running.fetch_sub(1, SeqCst);
        if path.ends_with(".xyz") {
            return Err("unsupported file".into());
        }
        Movie::default().probe(path)
    }
}

fn names(s: &Session) -> Vec<String> {
    let mut items: Vec<_> = s.project.items.values().filter(|i| !i.is_folder()).collect();
    items.sort_by_key(|i| i.id.0);
    items.iter().map(|i| i.name.clone()).collect()
}

#[test]
fn a_background_import_probes_on_a_pool_and_keeps_the_files_order_and_errors() {
    let paths: Vec<String> = (0..12).map(|k| if k == 5 { "/m/clip05.xyz".to_string() } else { format!("/m/clip{k:02}.mp4") }).collect();
    let slow = Arc::new(Slow::default());
    let mut s = Session { importer: Some(slow.clone()), ..Default::default() };
    let r = s.execute("file.import", json!({"paths": paths, "background": true})).unwrap();
    assert!(r["job"].is_string(), "{r}");
    s.execute("jobs.wait", json!({})).unwrap();
    let most = slow.most.load(std::sync::atomic::Ordering::SeqCst);
    assert!((2..=PROBE_THREADS).contains(&most), "{most} probes at once");
    // The same import in one go (one after another, on this thread).
    let mut serial = Session { importer: Some(Arc::new(Slow { each_ms: Some(0), ..Default::default() })), ..Default::default() };
    let r = serial.execute("file.import", json!({"paths": paths})).unwrap();
    assert_eq!(names(&s), names(&serial), "the files' order");
    assert_eq!(names(&s).len(), 11);
    let rec = s.job_log.iter().find(|j| j.kind == "import").expect("the import's record");
    assert_eq!(rec.result["errors"], r["errors"], "the same errors");
    assert_eq!(rec.result["errors"].as_array().map(Vec::len), Some(1));
    let selected: Vec<u64> = s.state.project_selection.iter().map(|i| i.0).collect();
    assert_eq!(rec.result["items"], json!(selected), "selected in the files' order");
}

#[test]
fn cancelling_a_background_import_stops_before_the_next_file() {
    use std::sync::atomic::Ordering::SeqCst;
    let paths: Vec<String> = (0..40).map(|k| format!("/m/clip{k:02}.mp4")).collect();
    let slow = Arc::new(Slow { each_ms: Some(30), ..Default::default() });
    let mut s = Session { importer: Some(slow.clone()), ..Default::default() };
    let job = s.execute("file.import", json!({"paths": paths, "background": true})).unwrap()["job"].as_str().unwrap().to_string();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while slow.started.load(SeqCst) < PROBE_THREADS && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    s.execute("jobs.cancel", json!({"job": job})).unwrap();
    let at_cancel = slow.started.load(SeqCst);
    s.execute("jobs.wait", json!({})).unwrap();
    let started = slow.started.load(SeqCst);
    assert!(started <= at_cancel + PROBE_THREADS, "{started} probes started, {at_cancel} when cancelled");
    assert!(started < 40);
    assert!(names(&s).is_empty(), "a cancelled import adds nothing");
    assert_eq!(s.job_log.iter().find(|j| j.kind == "import").map(|j| j.status.as_str()), Some("cancelled"));
}
