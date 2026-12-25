//! The fork's UI tests as modules of one binary (they were 45 `ui_custom_<x>.rs` binaries
//! plus one more). Run one module with `--test ui_custom -- <x>::`. A module that renders or
//! changes process-wide state takes `common::turn()` first.

mod addons;
mod adjustment_clips; // Adjustment clips
mod ai_memory;
mod ai_models;
mod ai_queue;
mod ai_runtime;
mod ai_storage;
mod ai_tabs;
mod animations; // Hollistic (In / Out animations)
mod arrows;
mod audio_bus;
mod audio_cache;
mod audio_chunks_kept;
mod audio_device_clock;
mod audio_mixer;
mod audio_restore;
mod auto_clip;
mod captions;
mod cleanup;
mod clip_inspector;
mod color_match;
mod common;
mod comp_ai;
mod content_fill;
mod control_jobs;
mod curves;
mod cutout;
mod cutout_fix;
mod detect;
mod dialogs_and_lists;
mod disk_trim;
mod dock_tabs;
mod edit_access;
mod edit_followups;
mod edit_polish;
mod edit_polish2;
mod edit_polish3;
mod edit_timeline;
mod editing_prefs;
mod effect_tiles;
mod eq;
mod export_prerender;
mod footage_log;
mod forms;
mod fx_handles;
mod geq;
mod hardware;
mod kept_frames;
mod keyframe_lane; // C1, the Edit timeline's keyframe lane
mod keys_offset;
mod library;
mod looks;
mod loudness;
mod make_versions;
mod markers;
mod markers_and_subclips;
mod mb_thumbs;
mod media_path;
mod menu_reasons;
mod my_assets; // Hollistic: My Assets
mod nle_new_and_reveal; // C6 / C7, New Helper / Camera / Light, parent links, Open in Clip Viewer, reveals
mod on_beat;
mod passive_gpu;
mod playback_sound;
mod playback_stats;
mod prerender_order;
mod prerender_passes;
mod preserve_pitch;
mod preview_audio_lost;
mod prop_menu;
mod properties_panel;
mod properties_text;
mod purge_ai_caches;
mod reframe;
mod screen_record; // Hollistic: Record Screen / Webcam
mod search_field;
mod seq_consistency;
mod speaker_cut;
mod stale_memos;
mod stand_ins;
mod title_tiles;
mod track_screen;
mod track_select;
mod transcript_panel; // Hollistic: Window ▸ Transcript
mod transition_align;
mod transitions;
mod trim;
mod upscale_panel;
mod version_menu;
mod viewer_fresh;
mod viewer_menu; // C8, the viewer's layer context menu
mod voice_cleanup_cancel; // Hollistic: L5
mod voice_record; // Hollistic: Record Voice-Over

/// A test that makes a comp 4K or wider (a buffer of 130 MB or more per layer, 530 MB
/// at 8K) takes the shared turn, so two such renders never run beside each other or beside the
/// module's other tests. Two 8K `stand_ins` tests without it ran out of memory under the loaded
/// gate (`memory allocation of 530841600 bytes failed`, exit 0xc0000409) and took the whole
/// binary down. Read from the sources, so it fails instead of aborting. And a test
/// that makes an 8K comp renders it on two frame threads (`common::two_render_threads`), or
/// under a low in-flight frame budget of its own (`Frames::set_frame_budget`).
#[test]
fn a_test_that_makes_a_4k_or_wider_comp_takes_the_turn() {
    const TURNS: [&str; 4] = ["turn()", "TURN.lock", "Turn.lock", "serial()"];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("ui_custom");
    // `"width": 3840` ... `"width": 7680` (the comps the tests make with `comp.new`), or a 4K / 8K
    // frame size passed to a helper (`setup(7680, 4320, …`).
    // The widest such comp in the body (0: none).
    let widest = |body: &str| {
        let mut w = 0;
        let mut rest = body;
        while let Some(i) = rest.find("\"width\"") {
            let tail = rest[i + 7..].trim_start_matches([':', ' ']);
            let len = tail.find(|c: char| !c.is_ascii_digit()).unwrap_or(tail.len());
            w = w.max(tail[..len].parse::<u32>().unwrap_or(0));
            rest = &rest[i + 7..];
        }
        if body.contains("7680, 4320") {
            w = w.max(7680);
        }
        if body.contains("3840, 2160") {
            w = w.max(3840);
        }
        w
    };
    let big = |body: &str| widest(body) >= 3840;
    let mut wrong = vec![];
    let mut few_threads = vec![];
    let mut seen_big = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.extension().is_none_or(|x| x != "rs") || name == "main.rs" {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
        for chunk in src.split("#[test]").skip(1) {
            // The test fn ends with the first `}` at the start of a line.
            let body = chunk.split("\n}\n").next().unwrap_or(chunk);
            if !big(body) {
                continue;
            }
            seen_big += 1;
            let fn_name = body.split("fn ").nth(1).and_then(|f| f.split('(').next()).unwrap_or("?");
            if !TURNS.iter().any(|t| body.contains(t)) {
                wrong.push(format!("{name}: {fn_name}"));
            }
            // The turn alone doesn't bound an 8K test: its queued frames go on
            // rendering on every core after it returns (and the turn passes on), so an 8K test
            // renders on two threads (`plain_playback_…` alone committed 14.7 GB on sixteen).
            // Or under a low in-flight frame budget of its own (`set_frame_budget`).
            if widest(body) >= 7680 && !body.contains("two_render_threads(") && !body.contains("set_frame_budget(") {
                few_threads.push(format!("{name}: {fn_name}"));
            }
        }
    }
    assert!(seen_big >= 4, "the scan found only {seen_big} big-comp tests (4 at 8K when written, 2081): has the pattern drifted?");
    assert!(wrong.is_empty(), "take `let _turn = crate::common::turn();` first in: {wrong:?}");
    assert!(
        few_threads.is_empty(),
        "an 8K comp renders on `crate::common::two_render_threads(&mut s)` or under `frames.set_frame_budget(…)` in: {few_threads:?}"
    );
}
