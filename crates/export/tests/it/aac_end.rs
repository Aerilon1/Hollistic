//! Hollistic: an H.264 / AAC export that stops while loud sound plays fades it out over its last
//! 10 ms, so the AAC encoder's last frame has no hard stop to ring on (a voice limited to
//! −1.5 dBTP decoded at +3.5 dBTP in the last two milliseconds of an export), and the rest of
//! the sound is untouched. The written file is decoded again by the app's own reader.

use std::path::Path;
use std::sync::Arc;

use effectcraft_export::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, JobOptions, export};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};

const SR: u32 = 48_000;

/// A steady 440 Hz tone at 0.8 on both channels.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let i0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let v = (0.8 * (std::f64::consts::TAU * 440.0 * (i0 + i) as f64 / f64::from(rate)).sin()) as f32;
                    [v, v]
                })
                .collect(),
        )
    }
}

#[test]
fn an_aac_export_fades_out_at_its_end() {
    let seconds = 1.0;
    let mut p = Project::default();
    let d = Tick::from_seconds_f64(2.0);
    let mut comp = Comp::new(16, 16, FrameRate::new(10, 1), d);
    let footage = Footage { path: "tone.wav".into(), kind: FootageKind::Audio, duration: d, has_audio: true, ..Default::default() };
    let fid = p.add_item("tone.wav", Default::default(), None, ItemKind::Footage(footage));
    comp.layers.push(build::layer(&mut p, &comp, "tone", LayerSource::Footage { item: fid }, (0, 0), None));
    // The export stops at 1 s while the tone (2 s) still plays.
    comp.work_area = (Tick::ZERO, Tick::from_seconds_f64(seconds));
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.audio = AudioOutput::On;
    om.audio_sample_rate = SR;
    om.audio_channels = 2;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/aac_end");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tone.mp4");
    let settings = RenderSettings { time_span: TimeSpan::WorkArea, ..Default::default() };
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &Tone,
        expr: None,
        accel: None,
        comp: cid,
        settings: &settings,
        output: &om,
        path: &path_s,
        sink: None,
        nested_switches: true,
        options: JobOptions::default(),
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert!(r.audio);
    let f = effectcraft_media::probe(&path).expect("probe our output");
    let pool = effectcraft_media::MediaPool::new();
    let n = (seconds * f64::from(SR)) as usize;
    let got = pool.audio_samples(&f, Tick::ZERO, n, SR);
    assert_eq!(got.len(), n * 2);
    let left: Vec<f32> = got.as_chunks::<2>().0.iter().map(|p| p[0]).collect();
    let peak = |a: &[f32]| a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // The body plays at its level up to the fade (AAC keeps a steady tone within a few percent).
    let body = peak(&left[n / 2..n - 960]);
    assert!((body - 0.8).abs() < 0.05, "body peak {body}");
    // The last 2 ms are the fade's tail: far below the tone.
    let tail = peak(&left[n - 96..]);
    assert!(tail < 0.25, "the last 2 ms peak at {tail}: the sound stops hard");
}
