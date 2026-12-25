//! Remove Dead Frames' logic (moved from `engine::commands::ai_retime`'s unit tests, 3115, plus the
//! analyses over a synthetic frame source).

use std::cell::Cell;
use std::sync::Arc;

use effectcraft_project::{DedupMap, Footage, FootageKind};
use effectcraft_raster::Image;
use effectcraft_raster::dedup::Method;
use effectcraft_retime::CANCELLED;
use effectcraft_retime::dead_frames::{Detect, analyse_cadence, analyse_similar, drawing_step, frame_count, kept_copy};

#[test]
fn detect_parses_cadence_steps() {
    assert_eq!(Detect::parse("cadence", None), Some(Detect::Cadence(None)));
    assert_eq!(Detect::parse("Cadence", Some(0.0)), Some(Detect::Cadence(None)));
    assert_eq!(Detect::parse("cadence", Some(3.0)), Some(Detect::Cadence(Some(3))));
    assert_eq!(Detect::parse("vmaf", Some(3.0)), Some(Detect::Similar(Method::Vmaf)));
    assert_eq!(Detect::parse("nope", None), None);
}

/// A numbered sequence with a gap counts the frames its numbering spans, as it plays.
#[test]
fn sequence_frame_count_spans_its_numbering() {
    let f = Footage { kind: FootageKind::Sequence, sequence: vec!["a_001.png".into(), "a_002.png".into(), "a_005.png".into()], ..Default::default() };
    assert_eq!(frame_count(&f), 5);
}

/// Frame `i` of 24 frames on twos: a bar at x = 10 + 25·(i / 2).
fn on_twos(i: i64) -> Option<Arc<Image>> {
    let mut img = Image::filled(320, 180, [0.2, 0.2, 0.2, 1.0]);
    let x0 = 10 + 25 * (i / 2) as u32;
    for y in 40..140 {
        for x in x0..(x0 + 24).min(320) {
            img.data[(y * 320 + x) as usize] = [0.9, 0.7, 0.3, 1.0];
        }
    }
    Some(Arc::new(img))
}

#[test]
fn the_similarity_analysis_keeps_one_frame_per_drawing() {
    let m = analyse_similar(&on_twos, "a.mp4", 24, Method::Ssim, 1.0, &|_, _| true).unwrap();
    assert_eq!(m.kept, (0..12).map(|d| d * 2).collect::<Vec<u32>>());
    assert_eq!((m.total, m.method.as_str(), m.timed), (24, "ssim", false));
}

#[test]
fn the_cadence_analysis_keeps_the_drawings_at_their_timing() {
    let m = analyse_cadence(&on_twos, "a.mp4", 24, None, &|_, _| true).unwrap();
    assert_eq!((m.method.as_str(), m.sensitivity, m.timed), ("cadence", 2.0, true));
    assert_eq!(m.kept.len(), 12);
    assert_eq!(drawing_step(&m), (2, true));
}

#[test]
fn an_analysis_stops_when_progress_says_so_and_names_a_file_nothing_decodes_from() {
    let polled = Cell::new(0);
    let stop = |_: u64, _: u64| {
        polled.set(polled.get() + 1);
        false
    };
    assert_eq!(analyse_similar(&on_twos, "a.mp4", 24, Method::Ssim, 1.0, &stop), Err(CANCELLED.to_string()));
    assert_eq!(polled.get(), 1, "stopped at the first poll");
    assert_eq!(analyse_cadence(&on_twos, "a.mp4", 24, None, &stop), Err(CANCELLED.to_string()));
    let none = |_: i64| None;
    assert_eq!(analyse_similar(&none, "a.mp4", 8, Method::Ssim, 1.0, &|_, _| true), Err("a.mp4: no frames could be decoded".into()));
    assert_eq!(analyse_cadence(&none, "b.mp4", 8, None, &|_, _| true), Err("b.mp4: no frames could be decoded".into()));
}

#[test]
fn a_kept_frames_copy_plays_at_the_drawing_rate_and_a_copy_of_a_copy_is_itself() {
    let f =
        Footage { frame_rate: effectcraft_time::FrameRate::new(24, 1), duration: effectcraft_time::FrameRate::new(24, 1).tick_of(24), ..Default::default() };
    let m = DedupMap { kept: (0..12).map(|d| d * 2).collect(), total: 24, method: "cadence".into(), sensitivity: 2.0, timed: true, packed_from: None };
    let k = kept_copy(&f, &m);
    assert_eq!((k.step, k.exact, k.packed), (2, true, false));
    assert_eq!(k.rate, effectcraft_time::FrameRate::new(24, 2));
    assert_eq!(k.copy.frame_rate, k.rate);
    assert_eq!(k.copy.native_rate, Some(f.frame_rate));
    let map = k.copy.dedup.as_ref().unwrap();
    assert!(!map.timed && map.packed_from == Some(f.frame_rate));
    // The copy already plays its drawings at real speed: it is kept as it is.
    let again = kept_copy(&k.copy, map);
    assert!(again.packed);
    assert_eq!((again.rate, again.copy.frame_rate), (k.rate, k.rate));
}
