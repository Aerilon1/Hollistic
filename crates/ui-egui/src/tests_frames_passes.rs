//! multi-pass pre-render (`frames_passes`): eviction by level, the proxy band,
//! the playable check.

use std::sync::Arc;

use super::super::{FrameImage, FrameKey, Frames, PreviewPlayhead};
use super::{milli, proxy_for, proxy_scale, runs, stand_in_filtering};

fn key(frame: i64, scale: u32) -> FrameKey {
    FrameKey { revision: 1, content: 7, comp: 1, frame, scale, view: 0, opts: 3 }
}

/// A CPU frame of `scale` (Full: 16 × 16 pixels).
fn frame(scale: u32) -> FrameImage {
    let side = (16 * scale as usize).div_ceil(1000);
    FrameImage::Cpu(Arc::new(egui::ColorImage::new([side, side], vec![egui::Color32::GRAY; side * side])))
}

fn insert(f: &Frames, k: FrameKey) {
    if let Ok(mut c) = f.cache.lock() {
        c.insert(k, frame(k.scale));
    }
}

const FULL: usize = 16 * 16 * 4;
const QUARTER: usize = 4 * 4 * 4;

#[test]
fn the_setting_maps_to_scales_and_only_coarser_proxies_count() {
    assert_eq!(proxy_scale("quarter"), Some(0.25));
    assert_eq!(proxy_scale("half"), Some(0.5));
    assert_eq!(proxy_scale("third").map(milli), Some(333));
    assert_eq!(proxy_scale("off"), None);
    assert_eq!(proxy_for(1000, Some(0.25)), Some(0.25));
    assert_eq!(proxy_for(250, Some(0.25)), None, "a viewer at the proxy's Resolution has no pass 1");
    assert_eq!(proxy_for(125, Some(0.25)), None);
    assert_eq!(proxy_for(1000, None), None, "Off");
}

/// Plan item 4: with a budget for N Full frames, a filled range keeps every proxy and evicts the
/// Full frames farthest from the playhead.
#[test]
fn a_filled_range_keeps_every_proxy_and_evicts_full_frames_farthest_from_the_playhead() {
    let (n, range) = (6usize, 20i64);
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(n * FULL + range as usize * QUARTER);
    f.set_preview_playhead(Some(PreviewPlayhead { series: key(0, 1000), cur: 0, start: 0, end: range - 1, step: 1, looping: true, second: 0 }));
    for fr in 0..range {
        insert(&f, key(fr, 250));
    }
    // Shown recently, so plain LRU would evict them first.
    for fr in 0..range {
        insert(&f, key(fr, 1000));
    }
    assert_eq!(f.cached_frames(&key(0, 250)), (0..range).collect::<Vec<_>>(), "every proxy is kept");
    assert_eq!(f.cached_frames(&key(0, 1000)), (0..n as i64).collect::<Vec<_>>(), "the Full frames nearest the playhead are kept");
    assert!(f.all_playable(&key(0, 1000), 0..range), "the whole range plays");
}

#[test]
fn frames_the_preview_doesnt_reach_still_go_first() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(3 * FULL);
    f.set_preview_playhead(Some(PreviewPlayhead { series: key(0, 1000), cur: 0, start: 0, end: 9, step: 1, looping: false, second: 0 }));
    let other = FrameKey { content: 99, ..key(0, 1000) };
    insert(&f, key(1, 250));
    insert(&f, other);
    insert(&f, key(0, 1000));
    insert(&f, key(1, 1000));
    // Over budget: the other comp's frame goes, not the reached Full frames or the proxy.
    assert!(!f.is_cached(&other));
    assert!(f.is_cached(&key(0, 1000)) && f.is_cached(&key(1, 1000)) && f.is_cached(&key(1, 250)));
}

#[test]
fn paused_the_least_recently_shown_finer_frame_goes_before_any_proxy() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_prerender_series(&key(0, 1000));
    f.set_budget(2 * FULL + 4 * QUARTER);
    for fr in 0..4 {
        insert(&f, key(fr, 250));
    }
    for fr in 0..3 {
        insert(&f, key(fr, 1000));
    }
    assert_eq!(f.cached_frames(&key(0, 250)), vec![0, 1, 2, 3], "the oldest frames are proxies, kept");
    assert_eq!(f.cached_frames(&key(0, 1000)), vec![1, 2], "the oldest Full frame went");
}

#[test]
fn off_evicts_as_before() {
    // No proxy scale: least recently shown first, whatever the scale.
    let f = Frames::default();
    f.set_budget(2 * FULL + 3 * QUARTER);
    insert(&f, key(0, 250));
    insert(&f, key(0, 1000));
    insert(&f, key(1, 1000));
    insert(&f, key(2, 1000));
    assert!(!f.is_cached(&key(0, 250)), "the oldest frame went, a proxy-sized one");
    assert_eq!(f.cached_frames(&key(0, 1000)), vec![1, 2]);
}

/// Plan item 8: the proxy band shows exactly the frames cached at the proxy scale but not at the
/// viewer's.
#[test]
fn the_proxy_band_matches_the_cache() {
    let f = Frames::default();
    for fr in [0, 1, 2, 3, 7, 8] {
        insert(&f, key(fr, 250));
    }
    for fr in [1, 2, 9] {
        insert(&f, key(fr, 1000));
    }
    insert(&f, FrameKey { content: 8, ..key(4, 250) }); // other content: not this series
    let band = f.proxy_only_frames(&key(0, 1000), 250);
    assert_eq!(band, vec![0, 3, 7, 8]);
    assert_eq!(runs(&band), vec![(0, 0), (3, 3), (7, 8)]);
    assert!(f.proxy_only_frames(&key(0, 250), 250).is_empty(), "a viewer at the proxy scale has no band");
}

#[test]
fn all_playable_counts_exact_frames_and_stand_ins() {
    let f = Frames::default();
    insert(&f, key(0, 1000));
    insert(&f, key(1, 250));
    assert!(f.all_playable(&key(0, 1000), 0..2));
    assert!(!f.all_playable(&key(0, 1000), 0..3), "frame 2 is nowhere");
    assert!(!f.all_playable(&FrameKey { opts: 4, ..key(0, 1000) }, 0..1), "never across options");
}

/// Paused, only the proxies of the series the passes fill are kept over finer
/// frames. Another content's proxies (an earlier edit's, another comp's) are plain frames:
/// kept over everything, they filled the budget after a few dozen edits and the idle passes
/// evicted their own Full frames as they rendered them, forever.
#[test]
fn paused_other_contents_proxies_go_least_recently_shown_first() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(3 * FULL + 2 * QUARTER);
    // Proxies of an older content of the comp (an edit since).
    let old = |fr: i64| FrameKey { content: 99, ..key(fr, 250) };
    for fr in 0..4 {
        insert(&f, old(fr));
    }
    f.set_prerender_series(&key(0, 1000));
    for fr in 0..3 {
        insert(&f, key(fr, 1000));
    }
    assert_eq!(f.cached_frames(&key(0, 1000)), vec![0, 1, 2], "the passes' Full frames are kept");
    assert_eq!(f.cached_frames(&old(0)), vec![2, 3], "the oldest stale proxies went");
}

/// Without a series to fill (Cache Frames When Idle never ran), paused eviction is upstream's
/// least recently shown first, proxy-sized frames too.
#[test]
fn paused_without_a_prerender_series_is_least_recently_shown_first() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(2 * FULL + 3 * QUARTER);
    insert(&f, key(0, 250));
    insert(&f, key(0, 1000));
    insert(&f, key(1, 1000));
    insert(&f, key(2, 1000));
    assert!(!f.is_cached(&key(0, 250)), "the oldest frame went, a proxy-sized one");
    assert_eq!(f.cached_frames(&key(0, 1000)), vec![1, 2]);
}

/// A stand-in is magnified bilinearly (CPU texture and GPU sampler) in both Viewer
/// Zoom Quality modes, keeping their minification; an exact frame keeps the blocks.
#[test]
fn stand_ins_are_magnified_smoothly_exact_frames_as_blocks() {
    use crate::panels::viewer::{zoom_sampler, zoom_texture_options};
    use eframe::wgpu::FilterMode;
    for smooth in [true, false] {
        let (o, s) = stand_in_filtering(true, zoom_texture_options(smooth), zoom_sampler(smooth));
        assert_eq!(o.magnification, egui::TextureFilter::Linear);
        assert_eq!(s.mag_filter, FilterMode::Linear);
        assert_eq!(o.minification, zoom_texture_options(smooth).minification);
        assert_eq!(s.min_filter, zoom_sampler(smooth).min_filter);
        let (o, s) = stand_in_filtering(false, zoom_texture_options(smooth), zoom_sampler(smooth));
        assert_eq!(o.magnification, egui::TextureFilter::Nearest);
        assert_eq!(s.mag_filter, FilterMode::Nearest);
    }
}

const HALF: usize = 8 * 8 * 4;

/// A preview of `key(_, 500)`'s series playing from `cur` (frames 0-99, not looping), 24 frames a second.
fn playing(cur: i64) -> PreviewPlayhead {
    PreviewPlayhead { series: key(0, 500), cur, start: 0, end: 99, step: 1, looping: false, second: 24 }
}

/// Playing at Half, a Full frame of the next second (its Half frame not
/// cached) is a stand-in candidate: kept over frames the preview doesn't reach, with Proxy
/// Pre-render on or off. One further ahead, or of another content, goes first.
#[test]
fn stand_in_candidates_of_the_next_second_are_kept_while_playing() {
    for proxy in [None, Some(0.25)] {
        let f = Frames::default();
        f.set_proxy_scale(proxy);
        f.set_budget(3 * FULL);
        f.set_preview_playhead(Some(playing(0)));
        let other = FrameKey { content: 9, ..key(1, 1000) };
        insert(&f, key(2, 1000));
        insert(&f, key(60, 1000));
        insert(&f, other);
        insert(&f, key(3, 1000));
        assert!(!f.is_cached(&key(60, 1000)), "{proxy:?}: beyond the next second, it went first");
        insert(&f, key(4, 1000));
        assert!(!f.is_cached(&other), "{proxy:?}: another content's frame went next");
        for fr in 2..5 {
            assert!(f.is_cached(&key(fr, 1000)), "{proxy:?}: frame {fr}'s stand-in is kept");
        }
    }
}

/// Proxy Pre-render on and paused after a preview stopped at frame 5, the
/// least recently shown frame is one the preview reaches: the one it reaches last goes instead. A
/// frame it doesn't reach goes first, least recently shown, as before. (Off: upstream's #595
/// least recently shown, `a_full_cache_keeps_the_frames_just_ahead_of_the_playhead`.)
#[test]
fn paused_the_frames_where_the_preview_stopped_stay() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(5 * HALF);
    let other = FrameKey { content: 9, ..key(1, 500) };
    insert(&f, other);
    for fr in [5, 6, 40, 41] {
        insert(&f, key(fr, 500));
    }
    f.set_preview_playhead(Some(playing(5)));
    f.set_preview_playhead(None);
    insert(&f, key(7, 500));
    assert!(!f.is_cached(&other), "not reached: least recently shown first");
    insert(&f, key(8, 500));
    assert!(f.is_cached(&key(5, 500)), "the frame on screen when it stopped stays");
    assert!(!f.is_cached(&key(41, 500)), "the frame it reaches last went");
    assert!(f.is_cached(&key(8, 500)), "never the frame just rendered");
}

/// The newest completed older revision stands in while a drag
/// renders, never while a preview plays.
#[test]
fn a_playing_preview_never_shows_an_older_revision() {
    let f = Frames::default();
    let at = |revision: u64, content: u64| FrameKey { revision, content, ..key(3, 500) };
    insert(&f, at(2, 8));
    let (shown, wanted) = (at(1, 6), at(3, 9));
    assert_eq!(f.get_for_viewer(&wanted, Some(&shown)).map(|(k, _)| k), Some(at(2, 8)), "a drag: the newest completed revision");
    f.set_preview_playhead(Some(playing(3)));
    assert!(f.get_for_viewer(&wanted, Some(&shown)).is_none(), "playing: never an older revision");
}

/// Cache Before Playback's range fits next to the proxies the range has
/// cached, not next to proxies for every frame.
#[test]
fn cache_before_playback_leaves_room_only_for_the_proxies_it_has() {
    use effectcraft_engine::Session;
    use effectcraft_engine::project::ItemId;
    use serde_json::json;
    let mut s = Session::default();
    let cid = s
        .execute("comp.new", json!({"name": "C", "width": 160, "height": 160, "duration": 20, "frameRate": 24}))
        .ok()
        .and_then(|v| v["comp"].as_u64())
        .map(ItemId);
    let Some(cid) = cid else { panic!("comp.new") };
    let app = crate::EffectcraftApp::new(s);
    let Some(c) = app.session.project.comp(cid).cloned() else { panic!("comp") };
    let full = 160 * 160 * 4;
    app.frames.set_budget(100 * full);
    let series = app.frame_series(cid, 1.0);
    let preset = app.session.prefs.preview.get(app.session.prefs.preview.current).clone();
    let plan = effectcraft_engine::preview::plan(&preset, &c, effectcraft_engine::time::Tick::ZERO);
    assert_eq!(app.proxy_scale_for(&series), Some(0.25), "Proxy Pre-render Resolution: Quarter by default");
    let none = app.frames_that_fit_before_playback(&c, &series, &plan);
    assert_eq!(none, 90, "no proxies cached: the whole 90 % for Full frames");
    assert!(none > app.frames_that_fit_passes(&c, 1.0), "the passes' cut leaves room for proxies");
    for fr in 0..16 {
        app.frames.insert_for_test(FrameKey { frame: fr, scale: 250, ..series }, frame(250));
    }
    // 16 proxies of 40 × 40 pixels: one Full frame's bytes.
    assert_eq!(app.frames_that_fit_before_playback(&c, &series, &plan), 89);
    // Integration 17 — a cut range counts only the proxies of the frames it keeps (the
    // ones cut off go first while it caches): room for 10.8 Full frames, every frame's proxy
    // (1/16 of one) cached, keeps 10 frames (10 × 17/16 ≤ 10.8), not 1 (480 proxies = 30 frames).
    app.frames.set_budget(12 * full);
    for fr in 16..480 {
        app.frames.insert_for_test(FrameKey { frame: fr, scale: 250, ..series }, frame(250));
    }
    assert_eq!((plan.first, plan.frames().count()), (0, 480));
    assert_eq!(app.frames_that_fit_before_playback(&c, &series, &plan), 10, "the kept frames' proxies only");
    let mut cut = plan;
    cut.end = 9;
    assert_eq!(app.frames_that_fit_before_playback(&c, &series, &cut), 10, "the cut range fits: no second cut");
}

/// Paused with Proxy Pre-render on, Cache Frames When Idle re-renders what
/// leaves its range: a frame the last preview doesn't reach (another content's, older than the
/// range's re-rendered frames) goes before any it reaches, or the range's farthest frames were
/// evicted and rendered again forever while that frame stayed.
#[test]
fn paused_idle_rendering_doesnt_evict_and_rerender_its_own_range_forever() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(5 * HALF);
    let other = FrameKey { content: 9, ..key(1, 500) };
    insert(&f, key(0, 500));
    insert(&f, other);
    f.set_preview_playhead(Some(playing(0)));
    f.set_preview_playhead(None);
    let mut renders = 0;
    for _ in 0..20 {
        for fr in 0..5 {
            if !f.is_cached(&key(fr, 500)) {
                insert(&f, key(fr, 500));
                renders += 1;
            }
        }
    }
    assert!(!f.is_cached(&other), "the frame the next Play doesn't show went");
    assert!((0..5).all(|fr| f.is_cached(&key(fr, 500))), "the range stays cached");
    assert_eq!(renders, 4, "each frame of the range rendered once");
}

/// Play, stop, then an edit: Cache Frames When Idle re-renders the range
/// with the new content. The last preview's position was the old content's, so its frames counted
/// as reached and stayed while the new ones went first: the range was evicted and rendered again
/// forever. Following the viewer's series drops it (and carries it over a scale change).
#[test]
fn an_edit_after_play_doesnt_keep_the_old_contents_frames_over_the_new_ones() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(5 * HALF);
    for fr in 0..5 {
        insert(&f, key(fr, 500));
    }
    f.set_preview_playhead(Some(playing(0)));
    f.set_preview_playhead(None);
    let new = |fr: i64| FrameKey { content: 8, ..key(fr, 500) };
    f.follow_viewer_series(&new(0));
    let mut renders = 0;
    for _ in 0..20 {
        for fr in 0..5 {
            if !f.is_cached(&new(fr)) {
                insert(&f, new(fr));
                renders += 1;
            }
        }
    }
    assert!((0..5).all(|fr| f.is_cached(&new(fr))), "the new range stays cached");
    assert!((0..5).all(|fr| !f.is_cached(&key(fr, 500))), "the old content's frames went");
    assert_eq!(renders, 5, "each frame of the range rendered once");
}

/// A Resolution change after Play (or Adaptive having played coarser): the
/// last preview's position carries over to the viewer's scale.
#[test]
fn the_last_preview_position_follows_a_scale_change() {
    let f = Frames::default();
    f.set_proxy_scale(Some(0.25));
    f.set_budget(5 * FULL);
    f.set_preview_playhead(Some(playing(5)));
    f.set_preview_playhead(None);
    f.follow_viewer_series(&key(0, 1000));
    let other = FrameKey { content: 9, ..key(1, 1000) };
    insert(&f, key(5, 1000));
    insert(&f, other);
    for fr in [6, 40, 41, 7] {
        insert(&f, key(fr, 1000));
    }
    assert!(!f.is_cached(&other), "not reached: least recently shown first");
    insert(&f, key(8, 1000));
    assert!(f.is_cached(&key(5, 1000)), "the frame on screen when it stopped stays, at the viewer's scale");
    assert!(!f.is_cached(&key(41, 1000)), "the frame it reaches last went");
}
