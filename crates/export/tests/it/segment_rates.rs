//! The encoder rates 2674 moved into shared helpers (`OutputModule::
//! target_kbps` / `webm_target_kbps`, `audio_track_bitrate`) equal the expressions the encoders
//! used before, for every setting, so an export encodes as before and
//! Segment Movie Files cuts at what is written.

use effectcraft_export::render_queue::*;
use effectcraft_export::{Job, JobOptions, audio_track_bitrate};
use effectcraft_project::{ItemId, Project};
use effectcraft_render::NoFootage;

const KBPS: [u32; 8] = [0, 1, 49, 50, 51, 2_000, 20_000, u32::MAX];

#[test]
fn video_bitrates_equal_the_old_encoder_expressions() {
    for kbps in KBPS {
        for (codec, webm_bitrate, rc) in [
            (WebmVideoCodec::Vp9, true, RateControlMode::Quality),
            (WebmVideoCodec::Vp9, false, RateControlMode::Bitrate),
            (WebmVideoCodec::Av1, true, RateControlMode::Quality),
            (WebmVideoCodec::Av1, false, RateControlMode::Bitrate),
        ] {
            let mut om = OutputModule::for_format(OutputFormat::WebM);
            (om.webm_codec, om.webm_bitrate, om.codec.rate_control, om.bitrate_kbps) = (codec, webm_bitrate, rc, kbps);
            // AV1: `av1_config`'s `om.bitrate_kbps.max(50)` in Bitrate mode.
            assert_eq!(om.target_kbps(), kbps.max(50));
            // VP9: `webm`'s `webm_bitrate.then_some(bitrate_kbps.max(50))`; AV1 in WebM: its rate control.
            let old = match codec {
                WebmVideoCodec::Vp9 => webm_bitrate.then_some(kbps.max(50)),
                WebmVideoCodec::Av1 => (rc == RateControlMode::Bitrate).then_some(kbps.max(50)),
            };
            assert_eq!(om.webm_target_kbps(), old, "{codec:?} bitrate {webm_bitrate} {rc:?} at {kbps}");
        }
    }
}

#[test]
fn audio_bitrates_equal_the_old_encoder_expressions() {
    let p = Project::default();
    let settings = RenderSettings::default();
    let rate = |om: &OutputModule| {
        audio_track_bitrate(&Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: ItemId(1),
            settings: &settings,
            output: om,
            path: "/s/a",
            sink: None,
            options: JobOptions::default(),
            nested_switches: true,
        })
    };
    for format in OutputFormat::ALL {
        for chans in [0u8, 1, 2, 6] {
            for sr in [4_000u32, 44_100, 48_000, 96_000, 400_000] {
                for af in [AudioFormat::S16, AudioFormat::S24, AudioFormat::F32] {
                    for opus in [0u32, 6, 128, 600] {
                        let mut om = OutputModule::for_format(format);
                        (om.audio, om.audio_channels, om.audio_sample_rate, om.audio_format, om.opus_bitrate_kbps) = (AudioOutput::On, chans, sr, af, opus);
                        let ch = if chans == 1 { 1u32 } else { 2 };
                        let bits = match af {
                            AudioFormat::S16 => 16,
                            AudioFormat::S24 => 24,
                            AudioFormat::F32 => 32,
                        };
                        let old = match format {
                            OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 => f64::from(160_000 * ch),
                            OutputFormat::ProRes | OutputFormat::Uncompressed => f64::from(sr.clamp(8_000, 192_000) * ch * bits),
                            OutputFormat::WebM => f64::from(opus.clamp(6, 510) * 1000),
                            _ => 0.0,
                        };
                        assert_eq!(rate(&om), old, "{format:?} {chans} ch {sr} Hz {af:?} opus {opus}");
                        om.audio = AudioOutput::Off;
                        assert_eq!(rate(&om), 0.0, "{format:?} Audio Output Off");
                    }
                }
            }
        }
    }
}
