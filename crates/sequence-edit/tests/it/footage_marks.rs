//! The Footage In / Out range maths without a `Session`.

use effectcraft_color::Label;
use effectcraft_project::footage_marks::{Marks, SourceRange};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_sequence_edit::footage_marks::{
    clip_range, footage_marks_range, footage_timing, label, label_parts, last_frame, marked_duration, marked_frames, trim_layer, view_points,
};
use effectcraft_time::{FrameRate, Tick};

use crate::{fixture, secs};

const FPS24: FrameRate = FrameRate { num: 24, den: 1 };

fn f24(n: i64) -> Tick {
    FPS24.tick_of(n)
}

/// A 96-frame, 24 fps movie, marked `marks` (frames, both inclusive).
fn movie(marks: Option<(i64, i64)>) -> Footage {
    Footage {
        path: "/media/clip.mov".into(),
        kind: FootageKind::Video,
        width: 64,
        height: 36,
        frame_rate: FPS24,
        duration: f24(96),
        has_video: true,
        marks: Marks(marks.map(|(a, b)| SourceRange { in_frame: a, out_frame: b, ..Default::default() })),
        ..Default::default()
    }
}

fn project_with(f: Footage) -> (Project, ItemId) {
    let mut p = Project::default();
    let id = p.add_item("clip.mov", Label::Aqua, None, ItemKind::Footage(f));
    (p, id)
}

#[test]
fn only_footage_with_a_duration_has_a_last_frame() {
    assert_eq!(last_frame(&movie(None)), Some(95));
    let still = Footage { kind: FootageKind::Still, ..movie(None) };
    assert_eq!(last_frame(&still), None);
    let unprobed = Footage { duration: Tick::ZERO, ..movie(None) };
    assert_eq!(last_frame(&unprobed), None);
    // A loop keeps the marks in the first pass.
    let looped = Footage { loop_count: 3, ..movie(None) };
    assert_eq!(last_frame(&looped), Some(95));
}

#[test]
fn marked_frames_clamp_to_the_file_as_it_is_now() {
    assert_eq!(marked_frames(&movie(None)), None);
    assert_eq!(marked_frames(&movie(Some((30, 60)))), Some((30, 60)));
    assert_eq!(marked_frames(&movie(Some((60, 500)))), Some((60, 95)));
    let shorter = Footage { duration: f24(50), ..movie(Some((60, 80))) };
    assert_eq!(marked_frames(&shorter), Some((49, 49)), "a shorter file clamps both ends, no panic");
}

#[test]
fn the_marked_range_ends_after_its_out_frame_or_at_the_files_end() {
    let (p, id) = project_with(movie(Some((30, 59))));
    assert_eq!(footage_marks_range(&p, id), Some((f24(30), f24(60))));
    assert_eq!(marked_duration(&p, id), Some(f24(30)));
    let (p, id) = project_with(movie(Some((10, 95))));
    assert_eq!(footage_marks_range(&p, id), Some((f24(10), f24(96))), "the last frame runs to the file's end");
    let (p, id) = project_with(movie(None));
    assert_eq!(footage_marks_range(&p, id), None);
    assert_eq!(footage_marks_range(&p, ItemId(9999)), None);
}

#[test]
fn the_label_names_the_range_in_timecode_and_frames() {
    assert_eq!(label(&movie(None)), None);
    let f = movie(Some((30, 69)));
    assert_eq!(label(&f), Some(format!("✂ {}–{} (40 frames)", f.timecode(30), f.timecode(69))));
    assert_eq!(label_parts(&f), Some((f.timecode(30), f.timecode(69), 40)));
}

#[test]
fn clip_range_takes_the_given_points_else_the_marks_else_everything() {
    let (p, id) = project_with(movie(Some((24, 47))));
    let full = f24(96);
    assert_eq!(clip_range(&p, id, None, None, full), Ok((f24(24), f24(48))));
    assert_eq!(clip_range(&p, id, Some(f24(10)), None, full), Ok((f24(10), f24(48))));
    assert_eq!(clip_range(&p, id, None, Some(f24(30)), full), Ok((f24(24), f24(30))));
    assert_eq!(clip_range(&p, id, Some(f24(5)), Some(f24(500)), full), Ok((f24(5), full)), "out is clamped to the source");
    assert_eq!(clip_range(&p, id, Some(f24(40)), Some(f24(40)), full), Err("the Out point must be after the In point".to_string()));
    let (p, id) = project_with(movie(None));
    assert_eq!(clip_range(&p, id, None, None, full), Ok((Tick::ZERO, full)));
}

#[test]
fn the_panel_points_leave_the_file_ends_open() {
    let (p, id) = project_with(movie(Some((24, 47))));
    assert_eq!(view_points(&p, id), Some((Some(f24(24)), Some(f24(48)))));
    let (p, id) = project_with(movie(Some((0, 95))));
    assert_eq!(view_points(&p, id), Some((None, None)));
    let still = Footage { kind: FootageKind::Still, ..movie(None) };
    let (p, id) = project_with(still);
    assert_eq!(view_points(&p, id), None, "stills keep the panel's own marks");
}

#[test]
fn trim_layer_starts_the_marked_range_at_the_layers_in_point() {
    let mut fx = fixture();
    let f = movie(Some((24, 47)));
    let item = fx.p.add_item("clip.mov", Label::Aqua, None, ItemKind::Footage(f));
    let comp = fx.comp().clone();
    let mut l = build::layer(&mut fx.p, &comp, "clip", LayerSource::Footage { item }, (64, 36), Some(f24(96)));
    l.in_point = secs(2.0);
    l.start_time = secs(2.0);
    trim_layer(&fx.p, item, &mut l, FrameRate::FPS_30);
    assert_eq!(l.in_point, secs(2.0));
    assert_eq!(l.out_point - l.in_point, secs(1.0), "24 frames at 24 fps, snapped to the comp's frames");
    assert_eq!(l.start_time, secs(2.0) - f24(24), "the source's marked In sits at the layer's In");
    // No marks: untouched.
    let (p, other) = project_with(movie(None));
    let mut m = l.clone();
    trim_layer(&p, other, &mut m, FrameRate::FPS_30);
    assert_eq!(m, l);
}

#[test]
fn footage_timing_gives_the_rate_the_last_frame_and_the_start_timecode() {
    let (p, id) = project_with(Footage { start_timecode: Some(86_400), ..movie(None) });
    assert_eq!(footage_timing(&p, id), Some((FPS24, Some(95), 86_400)));
    let still = Footage { kind: FootageKind::Still, ..movie(None) };
    let (p, id) = project_with(still);
    assert_eq!(footage_timing(&p, id), Some((FPS24, None, 0)));
    assert_eq!(footage_timing(&p, ItemId(9999)), None);
}

// Logged footage markers.
#[test]
fn a_ranged_marker_spans_its_frames_and_a_point_marker_none() {
    use effectcraft_project::Marker;
    use effectcraft_sequence_edit::footage_marks::{insert_user_marker, marker_frames, marker_subclip_name};
    let mut f = movie(None);
    let m = |t: i64, d: i64, c: &str| Marker { time: f24(t), duration: f24(d), comment: c.into(), ..Default::default() };
    assert_eq!(marker_frames(&f, &m(10, 5, "")), Some((10, 14)));
    assert_eq!(marker_frames(&f, &m(10, 0, "")), None);
    assert_eq!(marker_frames(&f, &m(90, 50, "")), Some((90, 95)), "clamped to the file");
    assert_eq!(marker_frames(&f, &m(200, 5, "")), None, "past the end");
    assert_eq!(insert_user_marker(&mut f, m(30, 0, "b")), 0);
    assert_eq!(insert_user_marker(&mut f, m(10, 0, "a")), 0);
    assert_eq!(insert_user_marker(&mut f, m(30, 0, "c")), 2, "an equal time goes after");
    assert_eq!(marker_subclip_name("clip.mov", &f, &m(10, 5, "Hi\nthere")), Some("Hi".into()));
    assert!(marker_subclip_name("clip.mov", &f, &m(10, 5, "")).is_some_and(|n| n.starts_with("clip.mov [")));
}

/// A rate change re-expresses the logged markers' times and durations on the same frames.
#[test]
fn rescaling_user_markers_keeps_their_frames() {
    use effectcraft_project::Marker;
    let mut f = movie(None);
    f.user_markers.0 = vec![Marker { time: f24(48), duration: f24(24), ..Default::default() }, Marker { time: f24(5), ..Default::default() }];
    let fps30 = FrameRate { num: 30, den: 1 };
    f.frame_rate = fps30;
    effectcraft_sequence_edit::footage_marks::rescale_user_markers(&mut f, FPS24);
    let m = &f.user_markers.0;
    assert_eq!((m[0].time, m[0].duration), (fps30.tick_of(48), fps30.tick_of(24)));
    assert_eq!((m[1].time, m[1].duration), (fps30.tick_of(5), Tick::ZERO));
    // The same rate changes nothing.
    effectcraft_sequence_edit::footage_marks::rescale_user_markers(&mut f, fps30);
    assert_eq!(f.user_markers.0[0].time, fps30.tick_of(48));
}
