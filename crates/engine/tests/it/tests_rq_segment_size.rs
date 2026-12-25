//! Settings ▸ Export ▸ Segment Movie Files cuts at the data rate of the frames the
//! file is written at (after the Output Module's Crop and Resize, `OutputModule::output_size`),
//! not the rendered size: a 4K comp resized to 720p is charged 720p's Auto bitrate, so its
//! segments come out near Segment Size MB. Segment Sequences (frames per folder) don't change.

use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_project::render_queue::{OutputFormat, ProResProfile, RenderQueueItem};

/// A 60 fps, 10 s comp of `w`×`h`, and a queue item for it in `format`.
fn comp_item(s: &mut Session, w: u32, h: u32, format: OutputFormat) -> RenderQueueItem {
    s.execute("comp.new", json!({"name": format!("{w}x{h}"), "width": w, "height": h, "frameRate": 60, "duration": 10})).unwrap();
    let mut item = RenderQueueItem::new(1, s.active_comp_id().unwrap());
    item.output.format = format;
    item.output.bitrate_auto = true;
    item.output.prores_profile = ProResProfile::Hq;
    item
}

/// The frame count of each segment `segments` cuts the item into.
fn per_segment(s: &Session, item: &RenderQueueItem, path: &str) -> Vec<u64> {
    let comp = s.project.comp(item.comp).unwrap();
    s.segments(item, path).iter().map(|(m, _)| m.settings.frame_count(comp)).collect()
}

fn session() -> Session {
    let mut s = Session::default();
    s.prefs.export.segment_movies = true;
    s.prefs.export.segment_movie_mb = 5;
    s
}

#[test]
fn movie_segments_follow_the_resized_and_cropped_size() {
    for format in [OutputFormat::H264, OutputFormat::ProRes] {
        let mut s = session();
        let uhd = comp_item(&mut s, 3840, 2160, format);
        let hd = comp_item(&mut s, 1920, 1080, format);
        let p720 = comp_item(&mut s, 1280, 720, format);
        let (uhd_n, hd_n, p720_n) = (per_segment(&s, &uhd, "/o/A.mov"), per_segment(&s, &hd, "/o/A.mov"), per_segment(&s, &p720, "/o/A.mov"));
        assert_ne!(uhd_n, p720_n, "{format:?}: the sizes must give different cuts for the test to mean anything");

        // Resize down: 4K written at 1280x720 cuts like a 720p comp.
        let mut down = uhd.clone();
        down.output.resize.enabled = true;
        down.output.resize.width = 1280;
        down.output.resize.lock_aspect = true;
        assert_eq!(down.output.output_size(s.project.comp(down.comp).unwrap(), &down.settings), (1280, 720));
        assert_eq!(per_segment(&s, &down, "/o/A.mov"), p720_n, "{format:?}: 4K resized to 720p");

        // Resize up: 720p written at 3840x2160 cuts like a 4K comp.
        let mut up = p720.clone();
        up.output.resize.enabled = true;
        up.output.resize.width = 3840;
        up.output.resize.lock_aspect = true;
        assert_eq!(per_segment(&s, &up, "/o/A.mov"), uhd_n, "{format:?}: 720p resized to 4K");

        // Crop: 4K cropped to its middle 1920x1080 cuts like a 1080p comp.
        let mut crop = uhd.clone();
        crop.output.crop.enabled = true;
        (crop.output.crop.left, crop.output.crop.right, crop.output.crop.top, crop.output.crop.bottom) = (960, 960, 540, 540);
        assert_eq!(per_segment(&s, &crop, "/o/A.mov"), hd_n, "{format:?}: 4K cropped to 1080p");
    }
}

#[test]
fn sequence_segments_keep_their_file_count_under_a_resize() {
    let mut s = session();
    s.prefs.export.segment_sequences = true;
    s.prefs.export.segment_sequence_files = 250;
    let item = comp_item(&mut s, 3840, 2160, OutputFormat::PngSequence);
    let mut down = item.clone();
    down.output.resize.enabled = true;
    down.output.resize.width = 1280;
    assert_eq!(per_segment(&s, &item, "/o/A_[#####].png"), [250, 250, 100]);
    assert_eq!(per_segment(&s, &down, "/o/A_[#####].png"), [250, 250, 100]);
}

/// An odd written size is cut at the size H.264 really codes (`coded_size` takes the
/// last row and column off), not the size the Resize asked for.
#[test]
fn odd_resizes_cut_at_the_coded_size() {
    let mut s = session();
    // Hollistic: the segment size must cut the two sizes differently at H.264 Auto's bitrate (with
    // 12 Mbps at 1080p30, 5 MB does; 4 and 7 MB hold the same number of frames of either).
    s.prefs.export.segment_movie_mb = 5;
    let uhd = comp_item(&mut s, 3840, 2160, OutputFormat::H264);
    let p720 = comp_item(&mut s, 1280, 720, OutputFormat::H264);
    let mut odd = uhd.clone();
    odd.output.resize.enabled = true;
    odd.output.resize.width = 1281;
    odd.output.resize.lock_aspect = true;
    let comp = s.project.comp(odd.comp).unwrap();
    assert_eq!(odd.output.frame_size(3840, 2160, 1.0), (1281, 721), "the Resize asks for an odd size");
    assert_eq!(odd.output.output_size(comp, &odd.settings), (1280, 720), "H.264 writes it even");
    let asked = effectcraft_engine::render_queue::bytes_per_frame(&odd.output, 1281, 721, 60.0);
    let uncoded = s.prefs.segment_frames(600, false, asked);
    assert_ne!(uncoded, Some(per_segment(&s, &p720, "/o/A.mp4")[0]), "the two sizes must cut differently for the test to mean anything");
    assert_eq!(per_segment(&s, &odd, "/o/A.mp4"), per_segment(&s, &p720, "/o/A.mp4"));
}

/// The AI upscale output's factor is part of the written size (and a Resize after it).
#[test]
fn ai_upscaled_outputs_cut_at_the_upscaled_size() {
    use effectcraft_project::render_queue::OutputUpscale;
    let mut s = session();
    let uhd = comp_item(&mut s, 3840, 2160, OutputFormat::H264);
    let p720 = comp_item(&mut s, 1280, 720, OutputFormat::H264);
    let mut hd = comp_item(&mut s, 1920, 1080, OutputFormat::H264);
    hd.settings.ai_upscale = Some(OutputUpscale { model: "test".into(), factor: 2 });
    assert_eq!(per_segment(&s, &hd, "/o/A.mp4"), per_segment(&s, &uhd, "/o/A.mp4"), "1080p upscaled 2x cuts like 4K");
    hd.output.resize.enabled = true;
    hd.output.resize.width = 1280;
    hd.output.resize.lock_aspect = true;
    assert_eq!(per_segment(&s, &hd, "/o/A.mp4"), per_segment(&s, &p720, "/o/A.mp4"), "then resized to 720p");
}

/// An item's second Output Module is cut by its own written size (`start_render`
/// hands `segments` each module's copy of the item), and the first keeps its own cuts.
#[test]
fn each_output_module_is_cut_by_its_own_size() {
    use std::sync::{Arc, Mutex};

    use effectcraft_engine::{ExportJob, ExportResult, Exporter};

    #[derive(Default)]
    struct Record(Mutex<Vec<(String, u64)>>);
    impl Exporter for Record {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            let n = job.project.comp(job.item.comp).map_or(0, |c| job.item.settings.frame_count(c));
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push((job.path.to_string(), n));
            Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
        }
    }

    let mut s = session();
    let uhd = comp_item(&mut s, 3840, 2160, OutputFormat::H264);
    let p720 = comp_item(&mut s, 1280, 720, OutputFormat::H264);
    let (uhd_n, p720_n) = (per_segment(&s, &uhd, "/o/A.mp4"), per_segment(&s, &p720, "/o/A.mp4"));
    let ex = Arc::new(Record::default());
    s.exporter = Some(ex.clone());
    let mut item = uhd.clone();
    item.output.output = effectcraft_engine::test_support::tmp_out("segsize/big.mp4");
    let mut small = item.output.clone();
    small.output = effectcraft_engine::test_support::tmp_out("segsize/small.mp4");
    small.resize.enabled = true;
    small.resize.width = 1280;
    small.resize.lock_aspect = true;
    item.extra_outputs.push(small);
    Arc::make_mut(&mut s.project).render_queue = vec![item];
    s.start_render(true).unwrap();
    s.poll_render();
    let calls = ex.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let cuts = |name: &str| calls.iter().filter(|(p, _)| p.contains(name)).map(|(_, n)| *n).collect::<Vec<_>>();
    assert_eq!(cuts("big_"), uhd_n, "{calls:?}");
    assert_eq!(cuts("small_"), p720_n, "{calls:?}");
}

/// A WebM with a set bitrate is cut at that bitrate (VP9 with Bitrate on, AV1 in
/// Bitrate mode: what the encoder targets), like an H.264 of the same fixed bitrate; a constant
/// quality WebM keeps the 8 Mbps estimate.
#[test]
fn webm_segments_follow_the_set_bitrate() {
    use effectcraft_project::render_queue::{RateControlMode, WebmVideoCodec};
    let mut s = session();
    let h264 = |s: &mut Session, kbps: u32| {
        let mut it = comp_item(s, 1920, 1080, OutputFormat::H264);
        (it.output.bitrate_auto, it.output.bitrate_kbps) = (false, kbps);
        per_segment(s, &it, "/o/A.mp4")
    };
    let (h2, h20, h8) = (h264(&mut s, 2_000), h264(&mut s, 20_000), h264(&mut s, 8_000));
    assert_ne!(h2, h8, "the bitrates must cut differently for the test to mean anything");
    assert_ne!(h20, h8);
    for kbps in [2_000, 20_000] {
        let want = if kbps == 2_000 { &h2 } else { &h20 };
        let mut vp9 = comp_item(&mut s, 1920, 1080, OutputFormat::WebM);
        (vp9.output.webm_codec, vp9.output.webm_bitrate, vp9.output.bitrate_kbps) = (WebmVideoCodec::Vp9, true, kbps);
        assert_eq!(&per_segment(&s, &vp9, "/o/A.webm"), want, "VP9 at {kbps} kbps");
        let mut av1 = comp_item(&mut s, 1920, 1080, OutputFormat::WebM);
        (av1.output.webm_codec, av1.output.codec.rate_control, av1.output.bitrate_kbps) = (WebmVideoCodec::Av1, RateControlMode::Bitrate, kbps);
        assert_eq!(&per_segment(&s, &av1, "/o/A.webm"), want, "AV1 at {kbps} kbps");
        // Constant quality: the bitrate field isn't what the encoder spends; 8 Mbps at 1080p as before.
        let mut q = vp9.clone();
        q.output.webm_bitrate = false;
        assert_eq!(per_segment(&s, &q, "/o/A.webm"), h8, "VP9 constant quality");
        let mut q = av1.clone();
        q.output.codec.rate_control = RateControlMode::Quality;
        assert_eq!(per_segment(&s, &q, "/o/A.webm"), h8, "AV1 constant quality");
    }
}

/// The sound track's rate (the exporter's `audio_bitrate`) is part of a segmented
/// movie's data rate; sequences and an exporter that writes no sound cut as before.
#[test]
fn movie_segments_count_the_exporters_audio_rate() {
    use std::sync::Arc;

    use effectcraft_engine::{ExportJob, ExportResult, Exporter};

    struct Sound(f64);
    impl Exporter for Sound {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
        }
        fn audio_bitrate(&self, _: &ExportJob) -> f64 {
            self.0
        }
    }

    let mut s = session();
    s.prefs.export.segment_movie_mb = 1;
    let mut it = comp_item(&mut s, 1920, 1080, OutputFormat::H264);
    (it.output.bitrate_auto, it.output.bitrate_kbps) = (false, 2_000);
    let mut more = it.clone();
    more.output.bitrate_kbps = 2_320;
    let (plain, with_sound) = (per_segment(&s, &it, "/o/A.mp4"), per_segment(&s, &more, "/o/A.mp4"));
    assert_ne!(plain, with_sound, "the rates must cut differently for the test to mean anything");
    s.exporter = Some(Arc::new(Sound(0.0)));
    assert_eq!(per_segment(&s, &it, "/o/A.mp4"), plain, "no sound track");
    s.exporter = Some(Arc::new(Sound(320_000.0)));
    assert_eq!(per_segment(&s, &it, "/o/A.mp4"), with_sound, "2 Mbps video + 320 kbit/s sound");
    s.prefs.export.segment_sequences = true;
    s.prefs.export.segment_sequence_files = 250;
    let png = comp_item(&mut s, 1920, 1080, OutputFormat::PngSequence);
    assert_eq!(per_segment(&s, &png, "/o/A_[#####].png"), [250, 250, 100]);
}

/// A WAV / AIFF is cut at the rate its writer (`export::webm::audio_file`)
/// writes: the module's sample rate (8–192 kHz), channels (1 or 2) and sample format (2, 3 or 4
/// bytes; AIFF's float is AIFF-C 32-bit), not as 16-bit stereo whatever the module says.
#[test]
fn audio_files_are_cut_at_the_written_sample_layout() {
    use effectcraft_project::render_queue::AudioFormat;
    let mut s = session();
    s.prefs.export.segment_movie_mb = 1;
    let cut = |s: &mut Session, format: OutputFormat, sr: u32, chans: u8, af: AudioFormat| {
        // 100 s, so that even 8 kHz mono (1.6 MB) is cut.
        s.execute("comp.new", json!({"name": "A", "width": 64, "height": 64, "frameRate": 60, "duration": 100})).unwrap();
        let mut it = RenderQueueItem::new(1, s.active_comp_id().unwrap());
        it.output.format = format;
        (it.output.audio_sample_rate, it.output.audio_channels, it.output.audio_format) = (sr, chans, af);
        per_segment(s, &it, "/o/A.wav").first().copied()
    };
    // Bytes per 60 fps frame: rate × channels × bytes per sample / 60.
    let want = |s: &Session, bytes_per_s: f64| s.prefs.segment_frames(6_000, false, bytes_per_s / 60.0);
    for format in [OutputFormat::Wav, OutputFormat::Aiff] {
        assert_eq!(cut(&mut s, format, 48_000, 2, AudioFormat::S16), want(&s, 48_000.0 * 2.0 * 2.0), "{format:?} 16-bit stereo");
        assert_eq!(cut(&mut s, format, 48_000, 2, AudioFormat::S24), want(&s, 48_000.0 * 2.0 * 3.0), "{format:?} 24-bit stereo");
        assert_eq!(cut(&mut s, format, 48_000, 2, AudioFormat::F32), want(&s, 48_000.0 * 2.0 * 4.0), "{format:?} float stereo");
        assert_eq!(cut(&mut s, format, 48_000, 1, AudioFormat::S16), want(&s, 48_000.0 * 2.0), "{format:?} 16-bit mono");
        assert_eq!(cut(&mut s, format, 4_000, 1, AudioFormat::S16), want(&s, 8_000.0 * 2.0), "{format:?} rate clamped to 8 kHz");
    }
    assert!(want(&s, 16_000.0).is_some() && want(&s, 192_000.0) != want(&s, 288_000.0), "the layouts must cut differently for the test to mean anything");
}
