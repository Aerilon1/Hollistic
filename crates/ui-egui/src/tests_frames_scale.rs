//! cross-scale stand-in frames (`frames_scale`).

use std::sync::Arc;

use super::super::{FrameImage, FrameKey, Frames};
use super::{derive, derive_factor, derived_key, pick, readout, short_readout};

fn key(scale: u32) -> FrameKey {
    FrameKey { revision: 1, content: 7, comp: 1, frame: 10, scale, view: 0, opts: 3 }
}

/// A `w` × `h` CPU frame whose pixel `i` has the grey value `f(i)`.
fn frame(w: usize, h: usize, f: impl Fn(usize) -> u8) -> FrameImage {
    let px = (0..w * h).map(|i| egui::Color32::from_rgba_premultiplied(f(i), f(i), f(i), 255)).collect();
    FrameImage::Cpu(Arc::new(egui::ColorImage::new([w, h], px)))
}

fn insert(f: &Frames, k: FrameKey, img: FrameImage) {
    if let Ok(mut c) = f.cache.lock() {
        c.insert(k, img);
    }
}

fn size_of(img: &FrameImage) -> [usize; 2] {
    img.size()
}

/// Wait (up to 5 s) for the derived frame of `wanted`.
fn wait_derived(f: &Frames, wanted: &FrameKey) -> bool {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 5.0 {
        if f.has_derived(wanted) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    false
}

#[test]
fn a_stand_in_never_crosses_content_comp_frame_view_or_options() {
    let wanted = key(500);
    for other in [
        FrameKey { content: 8, ..key(1000) },
        FrameKey { comp: 2, ..key(1000) },
        FrameKey { frame: 11, ..key(1000) },
        FrameKey { view: 1, ..key(1000) },
        FrameKey { opts: 4, ..key(1000) },
    ] {
        let f = Frames::default();
        insert(&f, other, frame(8, 8, |_| 9));
        assert!(f.get_for_viewer(&wanted, None).is_none(), "stood in from {other:?}");
        assert!(f.get_for_viewer(&wanted, Some(&other)).is_none(), "stood in from the shown {other:?}");
        assert!(!f.playable(&wanted), "playable from {other:?}");
    }
    // The same frame at another scale (another revision of the same content too) does.
    let f = Frames::default();
    insert(&f, FrameKey { revision: 9, ..key(1000) }, frame(8, 8, |_| 9));
    assert_eq!(f.get_for_viewer(&wanted, None).map(|(k, _)| k.scale), Some(1000));
    assert!(f.playable(&wanted));
}

#[test]
fn the_nearest_finer_scale_stands_in_first_then_the_nearest_coarser() {
    assert_eq!(pick(500, [250, 333, 1000, 750].into_iter()), Some(750));
    assert_eq!(pick(500, [250, 333].into_iter()), Some(333));
    assert_eq!(pick(500, [500].into_iter()), None);
    assert_eq!(pick(500, std::iter::empty()), None);
    let f = Frames::default();
    let wanted = key(500);
    // GPU-less test frames: sizes tell them apart. No whole ratio (1000 / 333 ≈ 3, but 333 is
    // coarser), so nothing is derived from the coarser ones.
    insert(&f, key(250), frame(2, 2, |_| 1));
    insert(&f, key(333), frame(3, 3, |_| 2));
    assert_eq!(f.get_for_viewer(&wanted, None).map(|(k, _)| k.scale), Some(333), "the nearest coarser");
    insert(&f, key(1000), frame(8, 8, |_| 3));
    insert(&f, key(750), frame(6, 6, |_| 4));
    let (k, img) = f.get_for_viewer(&wanted, None).unwrap_or((key(0), frame(1, 1, |_| 0)));
    assert!(k.scale == 750 || k == derived_key(&wanted), "the nearest finer (or the frame derived from Full): {k:?}");
    if k.scale == 750 {
        assert_eq!(size_of(&img), [6, 6]);
    }
    assert!(f.scale_index_agrees());
}

#[test]
fn the_exact_frame_replaces_its_stand_in_and_a_stand_in_is_never_stored_under_the_wanted_key() {
    let f = Frames::default();
    let wanted = key(500);
    insert(&f, key(1000), frame(8, 8, |i| i as u8));
    let (shown, _) = f.get_for_viewer(&wanted, None).unwrap_or((wanted, frame(1, 1, |_| 0)));
    assert_ne!(shown, wanted, "a stand-in comes with its own key");
    // Its derived frame is made, and it is still not the wanted key.
    assert!(wait_derived(&f, &wanted));
    let (derived, img) = f.get_for_viewer(&wanted, Some(&shown)).unwrap_or((wanted, frame(1, 1, |_| 0)));
    assert_eq!(derived, derived_key(&wanted));
    assert_ne!(derived, wanted);
    assert_eq!(size_of(&img), [4, 4], "Full 8 × 8 → Half 4 × 4");
    assert!(!f.is_cached(&wanted), "never stored under the wanted key");
    assert_eq!(f.cached_frames(&wanted), Vec::<i64>::new(), "the cache bar counts exact frames only");
    // The exact frame arrives: it shows, and the derived one goes.
    insert(&f, wanted, frame(4, 4, |_| 200));
    assert_eq!(f.get_for_viewer(&wanted, Some(&derived)).map(|(k, _)| k), Some(wanted));
    assert!(!f.has_derived(&wanted));
    assert_eq!(f.stand_in_of(&derived), Some((wanted, 1000)));
    assert_eq!(f.wanted_scale(&derived), 500);
    assert_eq!(f.wanted_scale(&wanted), 500);
    // The Full frame stood in for Half; shown exactly at Full again, it is no stand-in.
    let full = key(1000);
    assert!(f.get_for_viewer(&key(500), None).is_some());
    assert!(f.get_for_viewer(&FrameKey { frame: 11, ..key(500) }, None).is_none(), "frame 11 isn't cached at any scale");
    let quarter = key(250);
    insert(&f, FrameKey { frame: 12, ..full }, frame(8, 8, |_| 1));
    let (k, _) = f.get_for_viewer(&FrameKey { frame: 12, ..quarter }, None).unwrap_or((quarter, frame(1, 1, |_| 0)));
    assert_eq!(f.wanted_scale(&k), 250, "a stand-in for Quarter");
    assert_eq!(f.get_for_viewer(&FrameKey { frame: 12, ..full }, Some(&k)).map(|(k, _)| k), Some(FrameKey { frame: 12, ..full }));
    assert_eq!(f.wanted_scale(&FrameKey { frame: 12, ..full }), 1000, "shown exactly: its own scale");
}

#[test]
fn a_derived_frame_is_served_only_while_its_source_is_cached() {
    let f = Frames::default();
    let wanted = key(250);
    let full = key(1000);
    insert(&f, full, frame(8, 8, |_| 50));
    f.derive_for(&wanted);
    assert!(wait_derived(&f, &wanted));
    assert_eq!(f.get_for_viewer(&wanted, None).map(|(k, _)| k), Some(derived_key(&wanted)));
    // The source leaves (evicted, or an edit dropped its content): no stand-in at all.
    if let Ok(mut c) = f.cache.lock() {
        c.remove(&full);
    }
    assert!(f.get_for_viewer(&wanted, None).is_none());
    assert!(!f.playable(&wanted));
    // A GPU frame isn't derived from (none in these tests), and coarser frames never are.
    insert(&f, key(125), frame(1, 1, |_| 1));
    f.derive_for(&wanted);
    assert!(!f.has_derived(&wanted));
}

#[test]
fn a_derived_frame_is_the_box_average_of_the_finer_frame() {
    assert_eq!(derive_factor(1000, 500), Some(2));
    assert_eq!(derive_factor(1000, 333), Some(3));
    assert_eq!(derive_factor(1000, 250), Some(4));
    assert_eq!(derive_factor(500, 250), Some(2));
    assert_eq!(derive_factor(1000, 750), None);
    assert_eq!(derive_factor(1000, 125), None, "8× is left to the texture averaging");
    assert_eq!(derive_factor(500, 1000), None);
    assert_eq!(derive_factor(1000, 0), None);
    // Other ratios at the nearest whole one not coarser than wanted.
    assert_eq!(derive_factor(1000, 420), Some(2), "Adaptive's Half floored by a limit: a frame of 500");
    assert_eq!(derive_factor(1000, 334), Some(3));
    assert_eq!(derive_factor(1000, 300), Some(3));
    assert_eq!(derive_factor(1000, 600), None, "under 2x");
    assert_eq!(derive_factor(1000, 200), None, "5x is left to the texture averaging");
    let px = |img: &egui::ColorImage| img.pixels.iter().map(|c| c.r()).collect::<Vec<u8>>();
    // Half: 2 × 2 boxes of a 4 × 2 frame.
    let full =
        egui::ColorImage::new([4, 2], [0u8, 10, 20, 30, 40, 50, 60, 70].iter().map(|v| egui::Color32::from_rgba_premultiplied(*v, *v, *v, 255)).collect());
    let half = derive(&full, 2);
    assert_eq!(half.size, [2, 1]);
    assert_eq!(px(&half), vec![25, 45], "(0+10+40+50)/4, (20+30+60+70)/4");
    // Third at an odd size: 7 × 4 → 3 × 2, the edge boxes average the pixels they have.
    let v = |i: usize| (i * 7 % 251) as u8;
    let full = egui::ColorImage::new([7, 4], (0..28).map(|i| egui::Color32::from_rgba_premultiplied(v(i), v(i), v(i), 255)).collect());
    let third = derive(&full, 3);
    assert_eq!(third.size, [3, 2], "ceil(7 / 3) × ceil(4 / 3)");
    let mut want = vec![];
    for by in 0..2 {
        for bx in 0..3 {
            let (mut sum, mut n) = (0u32, 0u32);
            for y in by * 3..(by * 3 + 3).min(4) {
                for x in bx * 3..(bx * 3 + 3).min(7) {
                    sum += u32::from(v(y * 7 + x));
                    n += 1;
                }
            }
            want.push(((sum + n / 2) / n) as u8);
        }
    }
    assert_eq!(px(&third), want);
    // The textures' own averaging (`fit_texture_by`) agrees, at every factor and an odd size.
    let full = egui::ColorImage::new([13, 9], (0..117).map(|i| egui::Color32::from_rgba_premultiplied(v(i), v(i * 3), v(i * 5), 255)).collect());
    for k in 2..=4 {
        assert_eq!(derive(&full, k), crate::frames::fit_texture_by(full.clone(), 1 << 20, k), "k = {k}");
    }
}

#[test]
fn while_playing_the_exact_frame_wins_over_any_stand_in() {
    let f = Frames::default();
    let wanted = key(500);
    insert(&f, key(1000), frame(8, 8, |_| 1));
    insert(&f, key(250), frame(2, 2, |_| 2));
    insert(&f, wanted, frame(4, 4, |_| 3));
    f.set_playing(true);
    for _ in 0..3 {
        assert_eq!(f.get_for_viewer(&wanted, Some(&key(1000))).map(|(k, _)| k), Some(wanted));
    }
    assert!(f.playable(&wanted));
    assert!(f.stand_in_of(&wanted).is_none(), "no stand-in was handed out");
}

#[test]
fn the_scale_index_follows_inserts_evictions_migrations_and_clears() {
    let f = Frames::default();
    f.set_budget(8 * 8 * 4 * 3);
    for s in [1000, 500, 250, 333] {
        insert(&f, key(s), frame(8, 8, |_| 1));
        assert!(f.scale_index_agrees(), "after {s}");
    }
    if let Ok(mut c) = f.cache.lock() {
        assert!(c.map.len() <= 3, "evicted to the budget");
        c.remove(&key(333));
    }
    assert!(f.scale_index_agrees());
    f.clear();
    assert!(f.scale_index_agrees());
    assert!(f.get_for_viewer(&key(500), None).is_none());
}

#[test]
fn the_readout_says_the_scale_shown_and_the_one_rendering() {
    assert_eq!(readout(500, 1000), "Half \u{2192} Full");
    assert_eq!(readout(1000, 250), "Full \u{2192} Quarter");
    assert_eq!(readout(333, 125), "Third \u{2192} 12%");
}

/// The viewer's keys at two scales differ only in their scale (the options leave it out), so the
/// same frame at the other scale is found.
#[test]
fn frame_keys_at_two_scales_differ_only_in_the_scale() {
    use effectcraft_engine::Session;
    use effectcraft_engine::project::ItemId;
    use serde_json::json;
    let mut s = Session::default();
    let comp = s.execute("comp.new", json!({"name": "C", "width": 8, "height": 8, "duration": 1})).ok().and_then(|v| v["comp"].as_u64()).map(ItemId);
    let Some(comp) = comp else { panic!("comp.new") };
    let app = crate::EffectcraftApp::new(s);
    let (full, half) = (app.frame_key(comp, 3, 1.0), app.frame_key(comp, 3, 0.5));
    assert_eq!((full.scale, half.scale), (1000, 500));
    assert_eq!(FrameKey { scale: 500, ..full }, half);
    assert_ne!(full, half);
}

/// The Resolution field's short readout (upstream's 84 px).
#[test]
fn the_short_readout_fits_the_resolution_field() {
    assert_eq!(short_readout(250, 1000), "1/4 \u{2192} Full");
    assert_eq!(short_readout(1000, 500), "Full \u{2192} 1/2");
    assert_eq!(short_readout(333, 420), "1/3 \u{2192} 42%");
}

/// A passive viewer showing a key exactly leaves the
/// main viewer's record that the same key stands in for another scale.
#[test]
fn a_passive_viewer_keeps_the_main_viewers_stand_in_record() {
    let f = Frames::default();
    insert(&f, key(1000), frame(8, 8, |_| 1));
    let (shown, _) = f.get_for_viewer(&key(250), None).unwrap_or((key(250), frame(1, 1, |_| 0)));
    assert_eq!(shown, key(1000));
    assert_eq!(f.wanted_scale(&shown), 250, "the main viewer shows Full for Quarter");
    assert!(f.get_for_passive_viewer(&key(1000), None).is_some());
    assert_eq!(f.wanted_scale(&shown), 250, "still, after a passive viewer showed Full exactly");
    assert!(f.get_for_viewer(&key(1000), None).is_some());
    assert_eq!(f.wanted_scale(&shown), 1000, "the main viewer shows it exactly: its own scale");
}

/// A frame only in the disk cache at another scale (a reopened project's
/// proxy) is read into RAM and stands in for the frame the viewer wants.
#[test]
fn a_disk_cached_proxy_stands_in_after_a_reopen() {
    use effectcraft_engine::Session;
    use effectcraft_engine::project::ItemId;
    use effectcraft_engine::render::RenderOpts;
    use effectcraft_engine::render::disk_cache::DiskCache;
    use effectcraft_engine::time::Tick;
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("ec-disk-stand-in-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let Ok(disk) = DiskCache::open(&dir, 1 << 30) else { panic!("disk cache") };
    let mut s = Session::default();
    let cid = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 64, "duration": 1})).ok().and_then(|v| v["comp"].as_u64()).map(ItemId);
    let Some(cid) = cid else { panic!("comp.new") };
    s.execute("layer.newSolid", json!({"color": "#808080"})).ok();
    let src = super::super::RenderSource {
        project: s.project.clone(),
        footage: Arc::new(effectcraft_engine::render::NoFootage),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: Some(disk.clone()),
    };
    let wait = |ok: &dyn Fn() -> bool| {
        for _ in 0..2000 {
            if ok() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        false
    };
    let opts = |scale: f64| RenderOpts { scale, ..RenderOpts::default() };
    let before = Frames::default();
    let base = FrameKey { revision: s.revision, content: before.content_of(&s.project, s.revision, cid), comp: cid.0, frame: 0, scale: 1000, view: 0, opts: 3 };
    let proxy = FrameKey { scale: 250, ..base };
    before.request(&src, proxy, cid, Tick::ZERO, opts(0.25));
    assert!(wait(&|| before.is_cached(&proxy) && before.inflight() == 0), "the proxy rendered");
    assert!(
        wait(&|| {
            disk.flush();
            disk.stats().writes > 0
        }),
        "and was written to the disk cache"
    );
    // Reopened: an empty RAM preview.
    let after = Frames::default();
    let wanted = FrameKey { content: after.content_of(&s.project, s.revision, cid), ..base };
    assert!(!after.playable(&wanted));
    assert!(wait(&|| after.request_disk_stand_in(&src, &wanted, cid, Tick::ZERO, opts(1.0))), "the disk has it at Quarter");
    assert!(wait(&|| after.playable(&wanted)), "read in, it stands in");
    assert_eq!(after.get_for_viewer(&wanted, None).map(|(k, _)| k.scale), Some(250));
    assert!(disk.stats().hits > 0, "read from the disk, not rendered");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Paused, the disk cache holding the exact frame too: no stand-in is read
/// beside it (the viewer's own request reads the exact one as fast; a Full stand-in for a Quarter
/// viewer was 16 times the bytes, every scrub step).
#[test]
fn no_disk_stand_in_is_read_when_the_exact_frame_is_on_disk() {
    use effectcraft_engine::Session;
    use effectcraft_engine::project::ItemId;
    use effectcraft_engine::render::RenderOpts;
    use effectcraft_engine::render::disk_cache::DiskCache;
    use effectcraft_engine::time::Tick;
    use serde_json::json;
    let dir = std::env::temp_dir().join(format!("ec-disk-exact-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let Ok(disk) = DiskCache::open(&dir, 1 << 30) else { panic!("disk cache") };
    let mut s = Session::default();
    let cid = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 64, "duration": 1})).ok().and_then(|v| v["comp"].as_u64()).map(ItemId);
    let Some(cid) = cid else { panic!("comp.new") };
    let src = super::super::RenderSource {
        project: s.project.clone(),
        footage: Arc::new(effectcraft_engine::render::NoFootage),
        expr: None,
        layer_cache: Arc::default(),
        gpu: None,
        gpu_display: false,
        disk: Some(disk.clone()),
    };
    let opts = |scale: f64| RenderOpts { scale, ..RenderOpts::default() };
    let f = Frames::default();
    let base = FrameKey { revision: s.revision, content: f.content_of(&s.project, s.revision, cid), comp: cid.0, frame: 0, scale: 250, view: 0, opts: 3 };
    let put = |k: FrameKey, o: RenderOpts| {
        disk.put_frame_now(
            super::super::frame_disk_key(&f.content_keys, &src.project, &k, super::super::opts_hash(&o)),
            1,
            1,
            &[0; 4],
            &effectcraft_engine::render::reads::ReadFiles::default(),
        );
    };
    // Frame 0: Full only on disk; frame 1: Full and the Quarter the viewer wants.
    put(FrameKey { scale: 1000, ..base }, opts(1.0));
    put(FrameKey { frame: 1, scale: 1000, ..base }, opts(1.0));
    put(FrameKey { frame: 1, ..base }, opts(0.25));
    assert!(f.request_disk_stand_in(&src, &base, cid, Tick::ZERO, opts(0.25)), "frame 0: its Full frame is read to stand in");
    let exact = FrameKey { frame: 1, ..base };
    assert!(!f.request_disk_stand_in(&src, &exact, cid, Tick::ZERO, opts(0.25)), "frame 1: the exact frame is on disk");
    let _ = std::fs::remove_dir_all(&dir);
}
