//! Auto Reframe's pure parts.

use std::sync::Arc;

use effectcraft_cuts::reframe::{Cancelled, analyse, bake_keys, fill_scale, key, simplify, skip_reason, times};
use effectcraft_raster::Image;
use effectcraft_time::Tick;

/// Moved from the engine lib's `commands::reframe::tests`.
#[test]
fn simplify_keeps_corners_only() {
    // Hold, ramp, hold.
    let pts: Vec<(f64, [f64; 2])> = (0..90)
        .map(|i| {
            let t = i as f64 / 30.0;
            let x = if t < 1.0 {
                100.0
            } else if t < 2.0 {
                100.0 + (t - 1.0) * 300.0
            } else {
                400.0
            };
            (t, [x, 50.0])
        })
        .collect();
    let k = simplify(&pts, 0.5);
    assert_eq!(k, vec![0, 30, 60, 89], "{k:?}");
    let keys = bake_keys(&pts, 7.0);
    assert_eq!(keys.len(), 4);
    assert!(keys.iter().all(|k| !k.spatial_auto));
}

#[test]
fn analysed_times_cover_the_clip_and_its_handles() {
    let (_, comp, mut l, _) = crate::project_with_layer(64, 36, 10.0, false);
    l.in_point = Tick::from_seconds_f64(4.0);
    l.out_point = Tick::from_seconds_f64(6.0);
    let t = times(&comp, &l);
    // 10 fps comp: every 1 / 15 s rounds to every frame; In - 2 s ..= Out + 2 s.
    assert_eq!(t.first().map(|t| t.seconds()), Some(2.0));
    assert!(t.last().is_some_and(|t| t.seconds() < 8.0 && t.seconds() > 7.8), "{:?}", t.last());
    assert!(t.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn the_key_ignores_trims_but_not_the_stretch() {
    // The helper's project has no comp item: the key's comp-rate part is empty, the rest counts.
    let (p, _, mut l, cid) = crate::project_with_layer(64, 36, 4.0, false);
    let a = key(&p, cid, &l);
    l.in_point = Tick::from_seconds_f64(1.0);
    assert_eq!(key(&p, cid, &l), a);
    l.stretch = 2.0;
    assert_ne!(key(&p, cid, &l), a);
}

#[test]
fn layers_that_cannot_be_reframed_say_why() {
    let (_, _, mut l, _) = crate::project_with_layer(160, 90, 2.0, false);
    // 16:9 source into 9:16 (aspect index 0 is 9:16).
    assert_eq!(skip_reason(&l, [160.0, 90.0], 0), None);
    assert_eq!(skip_reason(&l, [90.0, 160.0], 0), Some("it already has the target aspect"));
    l.stretch = -1.0;
    assert_eq!(skip_reason(&l, [160.0, 90.0], 0), Some("it plays in reverse (Time-Reverse it back first)"));
}

#[test]
fn a_wide_source_fills_the_height_a_tall_one_the_width() {
    // 16:9 source in a 1080 x 1920 comp, framed 9:16: scale to the comp's height.
    assert!((fill_scale([1920.0, 1080.0], 0, 1080.0, 1920.0) - 177.777_777_8).abs() < 1e-6);
    // A 1:2 source is narrower than 9:16: it fills the width.
    assert!((fill_scale([540.0, 1080.0], 0, 1080.0, 1920.0) - 200.0).abs() < 1e-6);
}

#[test]
fn a_progress_callback_that_says_stop_cancels_the_analysis() {
    let (_, _, l, _) = crate::project_with_layer(64, 36, 2.0, false);
    let get = |_: Tick| Some((Arc::new(Image::new(64, 36)), [0.0, 0.0]));
    let ts: Vec<Tick> = (0..20).map(|i| Tick::from_seconds_f64(i as f64 / 10.0)).collect();
    let r = analyse(&get, &l, [64.0, 36.0], &ts, None, &|_, _| false);
    assert_eq!(r.err(), Some(Cancelled));
    let r = analyse(&get, &l, [64.0, 36.0], &ts, None, &|_, _| true).unwrap();
    assert_eq!(r.frames.len(), 20);
    assert!(!r.faces);
}

/// The key names the footage's file, not its folder: a relative path resolved on
/// open, a moved or relinked file keep it; another file changes it.
#[test]
fn the_key_ignores_the_folder_not_the_file() {
    let (mut p, _, l, item) = crate::project_with_layer(64, 36, 4.0, false);
    let set_path = |p: &mut effectcraft_project::Project, path: &str| {
        if let Some(effectcraft_project::ItemKind::Footage(f)) = p.items.get_mut(&item).map(|i| &mut i.kind) {
            f.path = path.into();
        }
    };
    let cid = effectcraft_project::ItemId(0);
    let a = key(&p, cid, &l);
    set_path(&mut p, "D:/footage/Synthetic.MOV");
    assert_eq!(key(&p, cid, &l), a);
    set_path(&mut p, "D:/footage/take2.mov");
    assert_ne!(key(&p, cid, &l), a);
}

/// Two files of the same name in different folders (two camera cards' `C0001.MP4`,
/// Replace Footage with the other one) are other frames when their lengths differ: the key tells
/// them apart. (Same name, size, rate and length: the key can't, as for Warp Stabilizer's.)
#[test]
fn a_file_of_the_same_name_and_another_length_changes_the_key() {
    let (mut p, _, l, item) = crate::project_with_layer(64, 36, 4.0, false);
    let set = |p: &mut effectcraft_project::Project, path: &str, secs: f64| {
        if let Some(effectcraft_project::ItemKind::Footage(f)) = p.items.get_mut(&item).map(|i| &mut i.kind) {
            f.path = path.into();
            f.duration = Tick::from_seconds_f64(secs);
        }
    };
    let cid = effectcraft_project::ItemId(0);
    set(&mut p, "D:/card A/C0001.MP4", 4.0);
    let a = key(&p, cid, &l);
    set(&mut p, "E:/card B/C0001.MP4", 3.0);
    assert_ne!(key(&p, cid, &l), a, "another clip of the same name");
    set(&mut p, "E:/moved/C0001.MP4", 4.0);
    assert_eq!(key(&p, cid, &l), a, "the same clip moved");
}
