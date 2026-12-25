//! Hollistic: the Export window's choices reach the queued item as the window shows them.
#![allow(clippy::unwrap_used)]
use super::*;
use effectcraft_engine::Session;
use effectcraft_engine::project::render_queue::{RenderQueueItem, VideoEncoder};

fn sequence(w: u32, h: u32, fps: u32) -> (Session, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Cut", "width": w, "height": h, "frameRate": fps, "duration": 1})).unwrap();
    let comp = s.active_comp_id().unwrap().0;
    (s, comp)
}

/// A draft that writes into a scratch folder of its own.
fn draft(comp: u64, tag: &str) -> (ExportDraft, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("hollistic-export-{tag}-{}", std::process::id()));
    let mut d = ExportDraft::new(comp, ExportFormat::H264);
    d.folder = Some(dir.to_string_lossy().into_owned());
    (d, dir)
}

/// Export, then the queued item (the render itself has no exporter in a bare session).
fn export(s: &mut Session, d: &ExportDraft) -> RenderQueueItem {
    let n = s.project.render_queue.len();
    let _ = run_export(s, d);
    assert_eq!(s.project.render_queue.len(), n + 1, "one item queued");
    s.project.render_queue.last().unwrap().clone()
}

#[test]
fn resolution_keeps_the_aspect_with_even_sides() {
    assert_eq!(resized(1920, 1080, 720), (1280, 720));
    assert_eq!(resized(1080, 1920, 720), (720, 1280), "a vertical video's short side is its width");
    assert_eq!(resized(64, 36, 1080), (1920, 1080));
    assert_eq!(resized(1000, 1000, 481), (482, 482));
    let (w, h) = resized(1998, 1080, 480);
    assert!(w % 2 == 0 && h == 480, "{w}x{h}");
}

#[test]
fn seven_twenty_p_at_thirty_fps_reaches_the_queued_item() {
    let (mut s, comp) = sequence(1920, 1080, 25);
    let (mut d, dir) = draft(comp, "720");
    d.resolution = Resolution::P720;
    d.fps = Some(30);
    let (rs, m) = planned(&s, &d).unwrap();
    let summary = export_summary_of(&s, &rs, &m, comp).unwrap();
    assert!(summary.starts_with("1280x720, 30 fps"), "{summary}");
    let it = export(&mut s, &d);
    let c = s.project.comp(ItemId(comp)).unwrap();
    assert!(it.output.resize.enabled);
    assert_eq!(it.output.output_size(c, &it.settings), (1280, 720));
    assert_eq!(it.settings.rate(c).as_f64(), 30.0);
    assert_eq!(it.output.format, OutputFormat::H264);
    assert!(it.output.bitrate_auto, "Recommended: the bitrate follows the size");
    assert_eq!(it.output.encoder, VideoEncoder::Auto, "GPU encoder on by default");
    assert_eq!(it.settings.time_span, TimeSpan::LengthOfComp);
    // The window's summary is what the item writes.
    assert_eq!(m.output_size(c, &rs), it.output.output_size(c, &it.settings));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn original_size_and_rate_leave_the_frames_as_drawn() {
    let (mut s, comp) = sequence(64, 36, 30);
    let (d, dir) = draft(comp, "orig");
    let it = export(&mut s, &d);
    assert!(!it.output.resize.enabled, "no resize: pre-rendered frames are used as they are");
    assert_eq!(it.settings.frame_rate, None);
    assert_eq!(it.settings.ai_upscale, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quality_sets_the_bitrate_or_the_codec_quality() {
    let (mut s, comp) = sequence(1920, 1080, 30);
    let (mut d, dir) = draft(comp, "quality");
    let auto = OutputModule { format: OutputFormat::H264, bitrate_auto: true, ..Default::default() }.effective_bitrate_kbps(1920, 1080, 30.0);
    d.quality = Quality::Low;
    let low = export(&mut s, &d);
    assert!(!low.output.bitrate_auto);
    assert_eq!(low.output.bitrate_kbps, (auto as f64 * 0.5).round() as u32);
    d.quality = Quality::High;
    assert_eq!(export(&mut s, &d).output.bitrate_kbps, auto * 2);
    d.bitrate_mbps = Some(12.5);
    assert_eq!(export(&mut s, &d).output.bitrate_kbps, 12_500, "Advanced ▸ Bitrate wins");
    d.bitrate_mbps = None;
    d.format = ExportFormat::WebM;
    d.quality = Quality::Low;
    let w = export(&mut s, &d);
    assert_eq!((w.output.format, w.output.quality, w.output.webm_bitrate), (OutputFormat::WebM, 70, false));
    d.format = ExportFormat::ProRes;
    d.quality = Quality::Low;
    assert_eq!(export(&mut s, &d).output.prores_profile, effectcraft_engine::project::render_queue::ProResProfile::Lt);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_loudness_sound_and_chapters_reach_the_module() {
    let (mut s, comp) = sequence(64, 36, 30);
    let (mut d, dir) = draft(comp, "adv");
    d.gpu = false;
    d.loudness = "streaming";
    d.mono = true;
    d.sample_rate = 44_100;
    d.chapters = ChapterMode::Off;
    d.keyframe_s = 1;
    let it = export(&mut s, &d);
    assert_eq!(it.output.encoder, VideoEncoder::Software);
    assert_eq!(it.output.loudness.target(), Some(-14.0));
    assert_eq!((it.output.audio_channels, it.output.audio_sample_rate), (1, 44_100));
    assert_eq!(it.output.chapters, ChapterMode::Off);
    assert_eq!(it.output.keyframe_interval, 30, "1 s at 30 fps");
    d.loudness = "off";
    assert_eq!(export(&mut s, &d).output.loudness.target(), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_file_name_and_folder_follow_the_format() {
    let (mut s, comp) = sequence(64, 36, 30);
    let (mut d, dir) = draft(comp, "path");
    d.name = Some("My Video".into());
    let p = export_path(&s, &d);
    assert_eq!(std::path::Path::new(&p), dir.join("My Video.mp4"));
    d.format = ExportFormat::Gif;
    assert_eq!(std::path::Path::new(&export_path(&s, &d)), dir.join("My Video.gif"));
    d.format = ExportFormat::Audio;
    let it = export(&mut s, &d);
    assert_eq!(it.output.format, OutputFormat::Wav);
    assert_eq!(s.resolve_output(&it).map(std::path::PathBuf::from), Some(dir.join("My Video.wav")));
    // Without a typed folder or name: the sequence's name in the queue's own folder.
    let plain = ExportDraft::new(comp, ExportFormat::WebM);
    let p = export_path(&s, &plain);
    assert!(p.ends_with("Cut.webm"), "{p}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn presets_set_the_choices_together_and_a_change_by_hand_leaves_them() {
    let (_, comp) = sequence(64, 36, 30);
    let mut d = ExportDraft::new(comp, ExportFormat::WebM);
    d.apply_preset(Preset::Shorts);
    assert_eq!((d.format, d.resolution, d.fps, d.loudness), (ExportFormat::H264, Resolution::P1080, Some(30), "streaming"));
    d.apply_preset(Preset::YouTube);
    assert_eq!((d.resolution, d.fps), (Resolution::P1080, None));
}

/// The summary names size, rate, length and codec; the work area changes the
/// length, and the range choice reaches the queued item's time span.
#[test]
fn the_export_summary_and_range_choice() {
    let (mut s, comp) = sequence(64, 36, 30);
    let (mut d, dir) = draft(comp, "range");
    let line = |s: &Session, d: &ExportDraft| {
        let (rs, m) = planned(s, d).unwrap();
        export_summary_of(s, &rs, &m, comp)
    };
    assert_eq!(line(&s, &d).as_deref(), Some("64x36, 30 fps, 0:00:01:00, H.264"));
    s.execute("comp.workArea", json!({"start": 0.0, "end": 0.5})).unwrap();
    d.work_area = true;
    assert_eq!(line(&s, &d).as_deref(), Some("64x36, 30 fps, 0:00:00:15, H.264"));
    assert_eq!(export(&mut s, &d).settings.time_span, TimeSpan::WorkArea);
    d.work_area = false;
    assert_eq!(line(&s, &d).as_deref(), Some("64x36, 30 fps, 0:00:01:00, H.264"), "whole video ignores the work area");
    assert_eq!(export(&mut s, &d).settings.time_span, TimeSpan::LengthOfComp);
    d.format = ExportFormat::Audio;
    assert_eq!(line(&s, &d).as_deref(), Some("0:00:01:00, WAV, 48 kHz"));
    assert!(planned(&s, &ExportDraft::new(comp + 999, ExportFormat::H264)).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_size_estimate_follows_the_bitrate() {
    let (s, comp) = sequence(1920, 1080, 30);
    let mut d = ExportDraft::new(comp, ExportFormat::H264);
    d.bitrate_mbps = Some(8.0);
    let (rs, m) = planned(&s, &d).unwrap();
    // 8 Mbit/s for one second, no sound.
    assert_eq!(estimated_size(&s, &rs, &m, comp).as_deref(), Some("1.0 MB"));
    d.format = ExportFormat::Gif;
    let (rs, m) = planned(&s, &d).unwrap();
    assert_eq!(estimated_size(&s, &rs, &m, comp), None, "never a guess");
}

/// Opening Export read the remembered folder inside `ctx.data_mut` and waited on its own lock
/// forever: the app hung on every Export click.
#[test]
fn opening_export_returns_with_the_remembered_folder() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (s, comp) = sequence(64, 36, 30);
        let ctx = egui::Context::default();
        ctx.data_mut(|d| d.insert_temp(last_export_dir_id(), "Exports".to_string()));
        open_export(&s, &ctx, comp);
        let _ = tx.send(ctx.data(|d| d.get_temp::<ExportDraft>(export_id())).and_then(|d| d.last_dir));
    });
    let got = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("open_export returned");
    assert_eq!(got.as_deref(), Some("Exports"));
}

#[test]
fn settings_default_output_folder_keeps_the_export_folder() {
    let (mut s, _) = sequence(64, 36, 30);
    assert!(!export_has_own_folder(&s), "unsaved, no folder in Settings: the last export's folder is used");
    s.prefs.export.default_output_folder = "Exports".into();
    assert!(export_has_own_folder(&s), "Settings ▸ Export ▸ Default Output Folder wins");
}

/// The Save to field shows one separator style.
#[test]
fn the_save_to_field_uses_one_separator_style() {
    if cfg!(windows) {
        assert_eq!(native("C:/Videos/Cut.mp4"), "C:\\Videos\\Cut.mp4");
    } else {
        assert_eq!(native("/v/Cut.mp4"), "/v/Cut.mp4");
    }
}

/// The Name and Save to fields keep what was typed as it is (a space at the end, an emptied field,
/// a closing slash); only the finished path is trimmed and falls back to the defaults.
#[test]
fn typed_names_and_folders_are_trimmed_only_in_the_path() {
    let (s, comp) = sequence(64, 36, 30);
    let (mut d, dir) = draft(comp, "typed");
    let folder = dir.to_string_lossy().into_owned();
    d.name = Some("My ".into());
    d.folder = Some(format!("{folder}{}", std::path::MAIN_SEPARATOR));
    assert_eq!(std::path::Path::new(&export_path(&s, &d)), dir.join("My.mp4"));
    assert_eq!(d.name.as_deref(), Some("My "), "the field still shows the space");
    d.name = Some("  ".into());
    d.folder = Some(format!(" {folder} "));
    assert_eq!(std::path::Path::new(&export_path(&s, &d)), dir.join("Cut.mp4"), "an empty name is the sequence's");
    d.folder = Some(String::new());
    assert_eq!(export_path(&s, &d), export_path(&s, &ExportDraft::new(comp, ExportFormat::H264)), "an empty folder is the default one");
    let mut next = ExportDraft::new(comp, ExportFormat::H264);
    d.remember_into(&mut next);
    assert_eq!(next.folder, None, "an emptied folder isn't remembered");
}

/// ProRes has a Quality and no bitrate: one set by hand for an earlier MP4 doesn't lock it.
#[test]
fn a_remembered_bitrate_locks_quality_only_where_it_counts() {
    for f in ExportFormat::ALL {
        assert_eq!(quality_applies(f, None), f.has_quality());
        assert_eq!(quality_applies(f, Some(10.0)), f.has_quality() && !f.has_bitrate());
    }
}

/// A name Windows can't use rendered the whole video, then failed when the file was put in place.
#[test]
fn a_name_with_characters_files_cant_have_still_exports() {
    let (mut s, comp) = sequence(64, 36, 30);
    let (mut d, dir) = draft(comp, "badname");
    d.name = Some("Trip: part 1/2?.".into());
    assert_eq!(std::path::Path::new(&export_path(&s, &d)), dir.join("Trip- part 1-2-.mp4"));
    let it = export(&mut s, &d);
    assert_eq!(s.resolve_output(&it).map(std::path::PathBuf::from), Some(dir.join("Trip- part 1-2-.mp4")));
    d.name = Some("...".into());
    assert_eq!(std::path::Path::new(&export_path(&s, &d)), dir.join("Cut.mp4"), "nothing usable: the sequence's name");
    // The sequence's own name, when none is typed.
    s.execute("project.rename", json!({"item": comp, "name": "Day 1: beach?"})).unwrap();
    d.name = None;
    let file = std::path::PathBuf::from(export_path(&s, &d));
    let name = file.file_name().unwrap().to_string_lossy().into_owned();
    assert!(!name.contains([':', '?']), "{name}");
    let _ = std::fs::remove_dir_all(&dir);
}
