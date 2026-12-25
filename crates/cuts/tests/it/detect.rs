//! Detect Objects' sampling and box helpers.

use effectcraft_cuts::detect::{DETECT_SIDE, MAX_SAMPLES, appearances, detector_frame, objects_into, sample_times};
use effectcraft_effects::ai_detect::{Detections, Obj};
use effectcraft_raster::Image;
use effectcraft_time::Tick;
use effectcraft_track::reframe::{Analysis, Obs};

/// Moved from the engine's `tests_detect::bounds_of_a_run`.
#[test]
fn bounds_of_a_run() {
    let (_, mut comp, mut l, _) = crate::project_with_layer(64, 36, 2.0, false);
    // 40 001 frames at 10 fps: step 2 gives 20 001 samples, one too many.
    let n = 2 * MAX_SAMPLES as i64 + 1;
    comp.duration = Tick::from_seconds_f64(n as f64 / 10.0);
    l.out_point = comp.duration;
    let t = sample_times(&comp, &l, "entire", 0.0).unwrap();
    assert!(t.len() <= MAX_SAMPLES, "{}", t.len());
    // Frames for the detector.
    let big = Image::new(7680, 4320);
    let small = detector_frame(big);
    assert_eq!((small.width, small.height), (DETECT_SIDE, DETECT_SIDE * 9 / 16));
    let hd = detector_frame(Image::new(1920, 1080));
    assert_eq!((hd.width, hd.height), (1920, 1080));
    // Auto Reframe keeps the largest box of each class.
    let mut d = Detections { rate: 10.0, w: 64, h: 36, model: "yolov9-s".into(), frames: Default::default() };
    d.frames.insert(
        0,
        vec![Obj { c: 16, s: 0.9, b: [0.0, 0.0, 0.1, 0.1] }, Obj { c: 16, s: 0.5, b: [0.2, 0.2, 0.6, 0.6] }, Obj { c: 0, s: 0.9, b: [0.0, 0.0, 1.0, 1.0] }],
    );
    let mut a = Analysis { w: 64, h: 36, frames: vec![Obs { t: 0.0, ..Default::default() }], cuts: vec![], faces: false };
    objects_into(&mut a, &d);
    let mut got: Vec<(u16, f32)> = a.frames[0].objects.iter().map(|o| (o.c, o.b[2])).collect();
    got.sort_by_key(|x| x.0);
    assert_eq!(got, [(0, 1.0), (16, 0.6)]);
}

/// An analysis frame just after a cut never takes the boxes of a detected frame just before
/// it (the new shot's window started on the old shot's subject and panned over).
#[test]
fn boxes_never_cross_a_cut() {
    // Detections at 5 a second: a person at the left until 2.0 s, at the right from 2.2 s.
    let mut d = Detections { rate: 5.0, w: 64, h: 36, model: "m".into(), frames: Default::default() };
    for i in 0..20i64 {
        let x = if i < 11 { 0.1 } else { 0.7 };
        d.frames.insert(i, vec![Obj { c: 0, s: 0.9, b: [x, 0.2, x + 0.2, 0.8] }]);
    }
    // The cut is at 2.05 s; analysis frames at 15 a second (2.0667 s is nearest to the detected
    // frame at 2.0 s, which is the old shot's).
    let frames = (0..60).map(|i| Obs { t: i as f64 / 15.0, ..Default::default() }).collect();
    let mut a = Analysis { w: 64, h: 36, frames, cuts: vec![2.05], faces: false };
    objects_into(&mut a, &d);
    for f in &a.frames {
        let x = f.objects.first().map(|o| o.b[0]).unwrap_or(f32::NAN);
        let want = if f.t < 2.05 { 0.1 } else { 0.7 };
        assert_eq!(x, want, "frame at {:.3} s", f.t);
    }
}

#[test]
fn sampling_follows_the_range_and_the_rate() {
    let (_, comp, l, _) = crate::project_with_layer(64, 36, 2.0, false);
    // 2 s at 10 fps = 20 frames; every frame, then 5 a second (every second frame).
    assert_eq!(sample_times(&comp, &l, "entire", 0.0).unwrap().len(), 20);
    assert_eq!(sample_times(&comp, &l, "entire", 5.0).unwrap().len(), 10);
    assert!(sample_times(&comp, &l, "nonsense", 0.0).is_err());
}

#[test]
fn appearances_bridge_short_absences() {
    let mut d = Detections { rate: 10.0, w: 64, h: 36, model: "m".into(), frames: Default::default() };
    let dog = || vec![Obj { c: 16, s: 0.8, b: [0.0, 0.0, 0.5, 0.5] }];
    for i in [0, 1, 2, 5, 6, 30] {
        d.frames.insert(i, dog());
    }
    // A 0.2 s gap (frames 3-4) is bridged at gap 0.3; frame 30 is a run of its own.
    let runs = appearances(&d, 16, 0.5, 0.3);
    assert_eq!(runs.len(), 2, "{runs:?}");
    assert!((runs[0].0 - 0.0).abs() < 1e-9 && (runs[0].1 - 0.7).abs() < 1e-6, "{runs:?}");
    assert_eq!(appearances(&d, 16, 0.5, 0.0).len(), 3);
    assert!(appearances(&d, 0, 0.5, 0.3).is_empty());
}
