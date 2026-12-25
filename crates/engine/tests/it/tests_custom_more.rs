//! Reload Footage keeps a conformed movie's frames: the file's length is measured in
//! frames at the file's own rate and lasts as long as they do at the rate the item is conformed to.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use effectcraft_project::{DedupMap, Footage, FootageKind, ItemId, ItemKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Movie(Arc<AtomicI64>);

/// A video of 12.4 frames at 30 fps (a container whose length isn't a whole number of frames).
struct Uneven;

impl effectcraft_engine::Importer for Uneven {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: 64,
            height: 32,
            has_video: true,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(12.4 / 30.0),
            ..Default::default()
        })
    }
}

/// A movie conformed to its own rate keeps the file's length on a reload (as
/// `Interpretation::apply` does), so an unchanged file keeps its kept-frames map: rounding the
/// length to whole frames made it "another length" on every reload.
#[test]
fn footage_reload_of_a_movie_conformed_to_its_own_rate_keeps_its_analysis() {
    let mut s = Session { importer: Some(Arc::new(Uneven)), ..Default::default() };
    let item = ItemId(s.execute("file.import", json!({"paths": ["take.mov"]})).unwrap()["items"][0].as_u64().unwrap());
    s.execute("file.interpretFootage", json!({"items": [item.0], "frameRate": 30})).unwrap();
    if let Some(ItemKind::Footage(f)) = Arc::make_mut(&mut s.project).item_mut(item).map(|i| &mut i.kind) {
        f.dedup = Some(DedupMap { kept: vec![0, 2, 4], total: 12, method: "ssim".into(), sensitivity: 50.0, ..Default::default() });
    }
    let conformed = footage(&s, item);
    assert_eq!(conformed.native_rate, Some(FrameRate::FPS_30), "conformed (to the same rate)");
    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    let reloaded = footage(&s, item);
    assert_eq!(reloaded.duration, conformed.duration, "the file's own length");
    assert!(reloaded.dedup.is_some(), "the unchanged file keeps its kept frames");
}

impl effectcraft_engine::Importer for Movie {
    /// A video of as many 30 fps frames as the counter says.
    fn probe(&self, path: &str) -> Result<Footage, String> {
        let duration = FrameRate::FPS_30.tick_of(self.0.load(Ordering::SeqCst));
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: 64,
            height: 32,
            has_video: true,
            frame_rate: FrameRate::FPS_30,
            duration,
            ..Default::default()
        })
    }
}

fn footage(s: &Session, item: ItemId) -> Footage {
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.clone(),
        _ => panic!("not footage"),
    }
}

/// A 12-frame movie conformed to 12 fps lasts 1 s; reloading the unchanged file leaves that length
/// and the kept-frames map (the reload measured the 12 frames at 30 fps: 0.4 s, and dropped the
/// map as another length). A file with 24 frames is 2 s at the conformed rate, and drops the map.
#[test]
fn footage_reload_keeps_a_conformed_movies_frames() {
    let frames = Arc::new(AtomicI64::new(12));
    let mut s = Session { importer: Some(Arc::new(Movie(frames.clone()))), ..Default::default() };
    let item = ItemId(s.execute("file.import", json!({"paths": ["take.mov"]})).unwrap()["items"][0].as_u64().unwrap());
    s.execute("file.interpretFootage", json!({"items": [item.0], "frameRate": 12})).unwrap();
    if let Some(ItemKind::Footage(f)) = Arc::make_mut(&mut s.project).item_mut(item).map(|i| &mut i.kind) {
        f.dedup = Some(DedupMap { kept: vec![0, 2, 4], total: 12, method: "ssim".into(), sensitivity: 50.0, ..Default::default() });
    }
    let conformed = footage(&s, item);
    assert_eq!(conformed.duration, Tick::from_seconds_f64(1.0), "12 frames at 12 fps");
    assert_eq!(conformed.native_rate, Some(FrameRate::FPS_30));

    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    let reloaded = footage(&s, item);
    assert_eq!(reloaded.duration, Tick::from_seconds_f64(1.0), "still 12 frames at 12 fps");
    assert_eq!(reloaded.frame_rate, conformed.frame_rate, "the conform stays");
    assert_eq!(reloaded.native_rate, Some(FrameRate::FPS_30), "the file's own rate is refreshed");
    assert!(reloaded.dedup.is_some(), "the kept frames are of the same file");

    frames.store(24, Ordering::SeqCst);
    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    let longer = footage(&s, item);
    assert_eq!(longer.duration, Tick::from_seconds_f64(2.0), "24 frames at 12 fps");
    assert!(longer.dedup.is_none(), "another length is other content");
}
