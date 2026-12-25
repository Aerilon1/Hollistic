//! Settings ▸ Export ▸ Segment Movie Files counts the sound track: a movie that
//! writes audio (Audio Output On, or Auto on a comp with sound) is cut at the video's rate plus
//! the audio encoder's own rate (AAC 160 kbit/s per channel in MP4, PCM in MOV, Opus's set rate
//! in WebM), so each file stays near Segment Size MB. Off, Auto on a silent comp, WAV / AIFF and
//! image sequences cut as before.

use effectcraft_engine::Session;
use effectcraft_project::render_queue::{AudioOutput, OutputFormat, RenderQueueItem};
use serde_json::json;

/// A 1080p 30 fps, 60 s comp (with a Tone layer when `sound`) and an item for it in `format`.
fn comp_item(s: &mut Session, sound: bool, format: OutputFormat) -> RenderQueueItem {
    s.execute("comp.new", json!({"name": "C", "width": 1920, "height": 1080, "frameRate": 30, "duration": 60})).unwrap();
    let cid = s.active_comp_id().unwrap();
    if sound {
        let r = s.execute("layer.newSolid", json!({"name": "Tone", "color": "#000000"})).unwrap();
        s.execute("effect.apply", json!({"comp": cid.0, "layers": [r["layer"]], "effect": "ec.audio.tone"})).unwrap();
        assert!(effectcraft_engine::render::audio::comp_has_audio(&s.project, cid), "the Tone layer must make the comp audible");
    }
    let mut item = RenderQueueItem::new(1, cid);
    item.output.format = format;
    (item.output.bitrate_auto, item.output.bitrate_kbps) = (false, 2_000);
    item
}

fn per_segment(s: &Session, item: &RenderQueueItem, path: &str) -> Vec<u64> {
    let comp = s.project.comp(item.comp).unwrap();
    s.segments(item, path).iter().map(|(m, _)| m.settings.frame_count(comp)).collect()
}

fn session() -> Session {
    let mut s = effectcraft_host::session();
    s.prefs.export.segment_movies = true;
    s.prefs.export.segment_movie_mb = 5;
    s.prefs.export.segment_sequences = true;
    s.prefs.export.segment_sequence_files = 500;
    s
}

/// The cut of `item` written without sound at `kbps` more video: what the sound track adds.
fn cut_with_extra_video(s: &Session, item: &RenderQueueItem, path: &str, extra_kbps: u32) -> Vec<u64> {
    let mut v = item.clone();
    v.output.audio = AudioOutput::Off;
    v.output.bitrate_kbps += extra_kbps;
    v.output.webm_bitrate = true;
    per_segment(s, &v, path)
}

#[test]
fn audio_on_and_off_cut_differently() {
    let mut s = session();
    let mut on = comp_item(&mut s, false, OutputFormat::H264);
    on.output.audio = AudioOutput::On;
    let mut off = on.clone();
    off.output.audio = AudioOutput::Off;
    let (on_n, off_n) = (per_segment(&s, &on, "/o/A.mp4"), per_segment(&s, &off, "/o/A.mp4"));
    assert_ne!(on_n, off_n, "a stereo AAC track makes the files bigger");
    // Stereo AAC is 320 kbit/s: the cut of a 2 320 kbps H.264 without sound.
    assert_eq!(on_n, cut_with_extra_video(&s, &on, "/o/A.mp4", 320));
    on.output.audio_channels = 1;
    assert_eq!(per_segment(&s, &on, "/o/A.mp4"), cut_with_extra_video(&s, &on, "/o/A.mp4", 160), "mono AAC");
}

#[test]
fn auto_audio_cuts_by_the_comp_sound() {
    let mut s = session();
    let mut silent = comp_item(&mut s, false, OutputFormat::H264);
    let mut loud = comp_item(&mut s, true, OutputFormat::H264);
    silent.output.audio = AudioOutput::Auto;
    loud.output.audio = AudioOutput::Auto;
    let mut off = silent.clone();
    off.output.audio = AudioOutput::Off;
    assert_eq!(per_segment(&s, &silent, "/o/A.mp4"), per_segment(&s, &off, "/o/A.mp4"), "Auto on a silent comp writes no sound");
    assert_eq!(per_segment(&s, &loud, "/o/A.mp4"), cut_with_extra_video(&s, &loud, "/o/A.mp4", 320), "Auto on a comp with sound");
}

#[test]
fn each_container_counts_its_own_audio_codec() {
    let mut s = session();
    // WebM: Opus at its set rate beside a 2 Mbps VP9.
    let mut webm = comp_item(&mut s, false, OutputFormat::WebM);
    (webm.output.audio, webm.output.webm_bitrate, webm.output.opus_bitrate_kbps) = (AudioOutput::On, true, 128);
    assert_eq!(per_segment(&s, &webm, "/o/A.webm"), cut_with_extra_video(&s, &webm, "/o/A.webm", 128));
    // ProRes (MOV): 48 kHz 16-bit stereo PCM is 1 536 kbit/s (Proxy, 200 MB files, so it shows).
    use effectcraft_project::render_queue::{AudioFormat, ProResProfile};
    s.prefs.export.segment_movie_mb = 200;
    let mut prores = comp_item(&mut s, false, OutputFormat::ProRes);
    prores.output.prores_profile = ProResProfile::Proxy;
    (prores.output.audio_sample_rate, prores.output.audio_format) = (48_000, AudioFormat::S16);
    let mut off = prores.clone();
    off.output.audio = AudioOutput::Off;
    prores.output.audio = AudioOutput::On;
    let bpf = |om| effectcraft_engine::render_queue::bytes_per_frame(om, 1920, 1080, 30.0);
    let with = s.prefs.segment_frames(1800, false, bpf(&off.output) + 1_536_000.0 / 8.0 / 30.0);
    assert_eq!(per_segment(&s, &prores, "/o/A.mov").first().copied(), with, "ProRes with PCM");
    assert_ne!(per_segment(&s, &prores, "/o/A.mov"), per_segment(&s, &off, "/o/A.mov"));
}

#[test]
fn audio_files_and_sequences_cut_as_before() {
    let mut s = session();
    // WAV: the file is the audio, already counted once.
    let mut wav = comp_item(&mut s, true, OutputFormat::Wav);
    wav.output.audio = AudioOutput::On;
    let bpf = effectcraft_engine::render_queue::bytes_per_frame(&wav.output, 1920, 1080, 30.0);
    assert_eq!(per_segment(&s, &wav, "/o/A.wav").first().copied(), s.prefs.segment_frames(1800, false, bpf));
    // An image sequence: Files per Segment frames per folder, sound or not.
    let mut png = comp_item(&mut s, true, OutputFormat::PngSequence);
    png.output.audio = AudioOutput::On;
    assert_eq!(per_segment(&s, &png, "/o/A_[#####].png"), [500, 500, 500, 300]);
}
