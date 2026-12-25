//! The Media Browser's thumbnails are made off the UI thread: a draw never waits
//! for a probe or a decode, at most `MAX_THUMB_JOBS` run at once, and the result lands on a later
//! frame. Movies are decoded small (the footage source's thumbnail path), stills as before.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::panels::media_panels::{MAX_THUMB_JOBS, browser_thumbnail, thumbnail_pixels, thumbnail_settled};

/// Probes block until opened; counts probes started, full frames and small decodes.
#[derive(Default)]
struct Gated {
    open: Mutex<bool>,
    cv: Condvar,
    probes: AtomicUsize,
    full: AtomicUsize,
    small: AtomicUsize,
}

impl Gated {
    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }
}

impl effectcraft_engine::Importer for Gated {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        self.probes.fetch_add(1, Ordering::SeqCst);
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
        let kind = if path.ends_with(".png") { FootageKind::Still } else { FootageKind::Video };
        Ok(Footage {
            path: path.into(),
            kind,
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

impl FootageSource for Gated {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        self.full.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new(Image::new(f.width, f.height)))
    }

    fn thumbnail_at(&self, _: ItemId, _: &Footage, _: Tick, max_side: u32) -> Option<Arc<Image>> {
        self.small.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new(Image::new(max_side, max_side * 9 / 16)))
    }
}

#[test]
fn a_draw_never_waits_for_a_thumbnail_and_at_most_two_are_made_at_once() {
    let g = Arc::new(Gated::default());
    let ctx = egui::Context::default();
    let paths = ["/clips/a.mp4", "/clips/b.mp4", "/clips/c.mp4"];
    // One frame asks for all three with room for three new ones: the probes block, the frame
    // doesn't.
    let t0 = Instant::now();
    let mut budget = 3;
    for p in paths {
        assert!(browser_thumbnail(Some(g.clone()), g.clone(), &ctx, p, &mut budget).is_none());
    }
    assert!(t0.elapsed() < Duration::from_secs(2), "the frame returned while the probes wait");
    let until = Instant::now() + Duration::from_secs(10);
    while g.probes.load(Ordering::SeqCst) < MAX_THUMB_JOBS && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(g.probes.load(Ordering::SeqCst), MAX_THUMB_JOBS, "at most {MAX_THUMB_JOBS} at once");
    assert_eq!(budget, 3 - MAX_THUMB_JOBS as u32, "the third waits for a later frame");
    assert!(!thumbnail_settled(&ctx, paths[0]));
    g.release();
    // Later frames pick the results up (and start the third).
    let until = Instant::now() + Duration::from_secs(20);
    while !paths.iter().all(|p| thumbnail_settled(&ctx, p)) && Instant::now() < until {
        for p in paths {
            let mut budget = 2;
            let _ = browser_thumbnail(Some(g.clone()), g.clone(), &ctx, p, &mut budget);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    for p in paths {
        let mut budget = 0;
        let (_, [w, h]) = browser_thumbnail(Some(g.clone()), g.clone(), &ctx, p, &mut budget).expect("a picture");
        assert_eq!((w, h), (128, 72), "{p}");
    }
    assert_eq!(g.probes.load(Ordering::SeqCst), 3, "each file probed once");
    assert_eq!((g.small.load(Ordering::SeqCst), g.full.load(Ordering::SeqCst)), (3, 0), "movies decode small");
}

#[test]
fn stills_keep_their_full_decode_and_fit_128_px() {
    let g = Arc::new(Gated::default());
    g.release();
    let (w, h, px) = thumbnail_pixels(g.as_ref(), g.as_ref(), "/clips/still.png").expect("a still");
    assert_eq!((w, h, px.len()), (128, 72, 128 * 72 * 4));
    assert_eq!((g.small.load(Ordering::SeqCst), g.full.load(Ordering::SeqCst)), (0, 1), "D75: stills keep their path");
}

/// A decode that panics on its thread settles the thumbnail (no picture)
/// and frees its place, instead of leaving the frame waiting (a repaint every 50 ms) forever.
#[test]
fn a_thumbnail_whose_decode_panics_settles_without_a_picture() {
    struct Panics;
    impl effectcraft_engine::Importer for Panics {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            Gated { open: Mutex::new(true), ..Default::default() }.probe(path)
        }
    }
    impl FootageSource for Panics {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            panic!("a decoder bug")
        }
        fn thumbnail_at(&self, _: ItemId, _: &Footage, _: Tick, _: u32) -> Option<Arc<Image>> {
            panic!("a decoder bug")
        }
    }
    let p = Arc::new(Panics);
    let ctx = egui::Context::default();
    let paths = ["/clips/bad1.mp4", "/clips/bad2.mp4", "/clips/bad3.mp4"];
    let until = Instant::now() + Duration::from_secs(20);
    while !paths.iter().all(|f| thumbnail_settled(&ctx, f)) && Instant::now() < until {
        for f in paths {
            let mut budget = 2;
            assert!(browser_thumbnail(Some(p.clone()), p.clone(), &ctx, f, &mut budget).is_none());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(paths.iter().all(|f| thumbnail_settled(&ctx, f)), "every panicked thumbnail settles (and frees its place for the next)");
}
