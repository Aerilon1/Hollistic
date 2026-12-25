//! Export loudness normalisation (Output Module ▸ Loudness), end to end through
//! `export`: generated signals in, the written file re-read and measured with the same BS.1770
//! meter. WAV, stereo, 48 kHz, 32-bit float unless a test says otherwise. Tolerances:
//! ±0.5 LU on the integrated loudness, the ceiling + 0.1 dB on the true peak.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use effectcraft_effects::loudness::{LoudnessMeter, Snapshot};
use effectcraft_export::render_queue::{AudioFormat, AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan, VideoEncoder};
use effectcraft_export::{ExportError, Job, JobOptions, Report, Sink, export, set_render_overlap, set_stream_workers};
use effectcraft_project::audio_mix::{LoudnessMode, LoudnessNorm};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};

const SR: u32 = 48_000;

/// The pipeline knobs (`set_render_overlap`, `set_stream_workers`) are process-wide: one test at a
/// time, across this module and `overlap` (one lock, now that they are one binary).
fn one() -> std::sync::MutexGuard<'static, ()> {
    crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Footage whose audio is a fixed 48 kHz stereo buffer, addressed by sample (any block split reads
/// the same samples); silence outside it.
struct Synth(Arc<Vec<f32>>);

impl FootageSource for Synth {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if rate != SR {
            return None;
        }
        let i0 = start.to_units_floor(i64::from(rate));
        let frames_in = (self.0.len() / 2) as i64;
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let n = i0 + i;
                    if (0..frames_in).contains(&n) { [self.0[2 * n as usize], self.0[2 * n as usize + 1]] } else { [0.0, 0.0] }
                })
                .collect(),
        )
    }
}

/// A deterministic white-noise source in [-1, 1].
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Pink-ish noise (Paul Kellet's economy filter), one channel.
fn pink(seconds: f64, seed: u64) -> Vec<f64> {
    let mut r = Lcg(seed);
    let (mut b0, mut b1, mut b2) = (0.0, 0.0, 0.0);
    (0..(seconds * f64::from(SR)) as usize)
        .map(|_| {
            let w = r.next();
            b0 = 0.99765 * b0 + w * 0.099_046;
            b1 = 0.963 * b1 + w * 0.296_516_4;
            b2 = 0.57 * b2 + w * 1.052_691_3;
            (b0 + b1 + b2 + w * 0.1848) * 0.2
        })
        .collect()
}

fn tone(hz: f64, amp: f64) -> impl Fn(usize) -> f64 {
    move |i| (i as f64 / f64::from(SR) * std::f64::consts::TAU * hz).sin() * amp
}

/// Speech-like pink-noise bursts (300 ms on, 150 ms off) plus a quiet 220 Hz tone; `same`: left =
/// right.
fn bursts(seconds: f64, same: bool) -> Vec<f32> {
    let (l, r) = (pink(seconds, 7), pink(seconds, if same { 7 } else { 11 }));
    let t = tone(220.0, 0.05);
    let on = |i: usize| (i % (SR as usize * 45 / 100)) < SR as usize * 30 / 100;
    (0..l.len()).flat_map(|i| [(if on(i) { l[i] } else { 0.0 } + t(i)) as f32, (if on(i) { r[i] } else { 0.0 } + t(i)) as f32]).collect()
}

/// A 20 dB crest-factor signal: a quiet noise floor with a 3 ms 2 kHz burst every 250 ms.
fn peaky(seconds: f64) -> Vec<f32> {
    let floor = pink(seconds, 3);
    let t = tone(2_000.0, 1.0);
    (0..floor.len())
        .flat_map(|i| {
            let burst = i % (SR as usize / 4) < SR as usize * 3 / 1000;
            let v = (floor[i] * 0.08 + if burst { t(i) } else { 0.0 }) as f32;
            [v, v * 0.9]
        })
        .collect()
}

fn measure(interleaved: &[f32], channels: u16) -> Snapshot {
    let mut m = LoudnessMeter::new(SR, channels, channels == 1).expect("meter");
    m.push(interleaved);
    m.snapshot()
}

/// `x` scaled to `lufs` (stereo).
fn at_lufs(mut x: Vec<f32>, lufs: f64) -> Vec<f32> {
    let got = measure(&x, 2).integrated.expect("audible");
    let g = 10f64.powf((lufs - got) / 20.0) as f32;
    x.iter_mut().for_each(|v| *v *= g);
    x
}

/// A comp of `seconds` with one layer playing `audio` (no pictures: an audio-only export).
fn project(seconds: f64) -> (Project, ItemId) {
    let mut p = Project::default();
    let d = Tick::from_seconds_f64(seconds);
    let mut comp = Comp::new(16, 16, FrameRate::new(24, 1), d);
    let footage = Footage { path: "signal.wav".into(), kind: FootageKind::Audio, duration: d, has_audio: true, ..Default::default() };
    let fid = p.add_item("signal.wav", Default::default(), None, ItemKind::Footage(footage));
    let l = build::layer(&mut p, &comp, "signal", LayerSource::Footage { item: fid }, (0, 0), None);
    comp.layers.push(l);
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn module(format: OutputFormat, target: Option<f64>) -> OutputModule {
    let mut om = OutputModule::for_format(format);
    om.audio = AudioOutput::On;
    om.audio_sample_rate = SR;
    om.audio_format = AudioFormat::F32;
    if let Some(t) = target {
        om.loudness = LoudnessNorm { mode: LoudnessMode::Target(t), ..LoudnessNorm::default() };
    }
    om
}

/// The files of one export (through a sink) and its report.
fn run(p: &Project, cid: ItemId, src: &dyn FootageSource, om: &OutputModule, path: &str) -> (Vec<(String, Vec<u8>)>, Report) {
    run_settings(p, cid, src, om, path, &RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() })
}

/// [`run`] with Render Settings `s`.
fn run_settings(p: &Project, cid: ItemId, src: &dyn FootageSource, om: &OutputModule, path: &str, s: &RenderSettings) -> (Vec<(String, Vec<u8>)>, Report) {
    let files: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Default::default();
    let into = files.clone();
    let sink: Box<Sink> = Box::new(move |name: &str, bytes: Vec<u8>| into.lock().expect("files").push((name.to_string(), bytes)));
    let job = Job {
        project: p,
        footage: src,
        expr: None,
        accel: None,
        comp: cid,
        settings: s,
        output: om,
        path,
        sink: Some(&*sink),
        nested_switches: true,
        options: JobOptions::default(),
    };
    let r = export(&job, &mut |_| true).expect("export");
    let files = std::mem::take(&mut *files.lock().expect("files"));
    (files, r)
}

/// A WAV export's bytes and report.
fn wav(src: &[f32], seconds: f64, om: &OutputModule) -> (Vec<u8>, Report) {
    let (p, cid) = project(seconds);
    let (files, r) = run(&p, cid, &Synth(Arc::new(src.to_vec())), om, "out.wav");
    let bytes = files.into_iter().find(|(n, _)| n.ends_with(".wav")).expect("a WAV").1;
    (bytes, r)
}

fn chunk<'a>(bytes: &'a [u8], name: &[u8; 4]) -> &'a [u8] {
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        if &bytes[at..at + 4] == name {
            return &bytes[at + 8..at + 8 + len];
        }
        at += 8 + len + len % 2;
    }
    panic!("no {:?} chunk", std::str::from_utf8(name));
}

/// The float samples of a 32-bit float WAV.
fn samples(bytes: &[u8]) -> Vec<f32> {
    chunk(bytes, b"data").as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The loudness note of a report.
fn note(r: &Report) -> String {
    let n = r.notes.iter().find(|n| n.text.starts_with("Loudness:")).unwrap_or_else(|| panic!("no loudness note in {:?}", r.notes));
    assert!(!n.warning, "the loudness note is informational");
    n.text.clone()
}

/// The gain a note reports ("gain +6.3 dB").
fn noted_gain(text: &str) -> f64 {
    let rest = &text[text.find("gain ").expect("gain") + 5..];
    rest[..rest.find(" dB").expect("dB")].parse().expect("a number")
}

#[test]
fn quiet_speech_is_normalised_to_the_target_and_the_ceiling() {
    let _one = one();
    let src = at_lufs(bursts(8.0, false), -30.0);
    let (bytes, r) = wav(&src, 8.0, &module(OutputFormat::Wav, Some(-14.0)));
    let out = samples(&bytes);
    assert_eq!(out.len(), src.len());
    let m = measure(&out, 2);
    let i = m.integrated.expect("audible");
    assert!((i + 14.0).abs() <= 0.5, "integrated {i} LUFS (target -14)");
    let tp = m.true_peak.expect("peak");
    assert!(tp <= -1.0 + 0.1, "true peak {tp} dBTP (ceiling -1)");
    let text = note(&r);
    assert!(text.contains("(target -14.0)") && text.contains("(ceiling -1.0)") && text.ends_with("measured before encoding"), "{text}");
    assert!(text.contains("LUFS integrated") && text.contains("LRA ") && text.contains("dBTP"), "{text}");
}

#[test]
fn a_peaky_signal_goes_through_the_limiter_and_holds_the_ceiling() {
    // -18.5 is just inside what the limiter lets this signal reach (see the next test).
    let _one = one();
    let src = at_lufs(peaky(6.0), -26.0);
    let (bytes, r) = wav(&src, 6.0, &module(OutputFormat::Wav, Some(-18.5)));
    let m = measure(&samples(&bytes), 2);
    let i = m.integrated.expect("audible");
    assert!((i + 18.5).abs() <= 0.5, "integrated {i} LUFS: {}", note(&r));
    let tp = m.true_peak.expect("peak");
    assert!(tp <= -0.9, "true peak {tp} dBTP over the ceiling");
    let text = note(&r);
    assert!(text.contains("limiter active") && !text.contains("limiter active 0.0 %"), "{text}");
}

/// The crest of `peaky` is about 17.6 dB (loudness to true peak) and its loudness sits in the
/// bursts, so at a -1 dBTP ceiling no gain brings it above about -18 LUFS: the limiter takes back
/// nearly what the gain adds. A -14 target can't be reached; the export holds the ceiling, stops
/// at the gain cap and says what it reached.
#[test]
fn a_peaky_signal_that_cannot_reach_the_target_holds_the_ceiling_and_reports_it() {
    let _one = one();
    let src = at_lufs(peaky(6.0), -26.0);
    let (bytes, r) = wav(&src, 6.0, &module(OutputFormat::Wav, Some(-14.0)));
    let m = measure(&samples(&bytes), 2);
    let i = m.integrated.expect("audible");
    let text = note(&r);
    assert!(i < -15.0 && i > -20.0, "integrated {i} LUFS: {text}");
    assert!(m.true_peak.expect("peak") <= -0.9, "true peak over the ceiling: {text}");
    // The note's measured loudness is the output's, not the target.
    assert!(text.contains("(target -14.0)") && text.contains(&format!("{i:.1} LUFS integrated")), "{text}");
}

#[test]
fn a_loud_signal_is_pure_gain() {
    let _one = one();
    let t = tone(1_000.0, 1.0);
    let n = pink(4.0, 5);
    let src: Vec<f32> = (0..n.len()).flat_map(|i| [(t(i) * 0.3 + n[i] * 0.05) as f32, (t(i) * 0.25 - n[i] * 0.05) as f32]).collect();
    let src = at_lufs(src, -8.0);
    let (bytes, r) = wav(&src, 4.0, &module(OutputFormat::Wav, Some(-14.0)));
    let out = samples(&bytes);
    // The raw mix as written (Off), and the exporter's gain: target − its integrated loudness.
    let plain = samples(&wav(&src, 4.0, &module(OutputFormat::Wav, None)).0);
    let i1 = measure(&plain, 2).integrated.expect("audible");
    let g = 10f64.powf((-14.0 - i1) / 20.0) as f32;
    let want: Vec<f32> = plain.iter().map(|x| x * g).collect();
    assert!(out == want, "the output is exactly the input × {g}");
    assert!(note(&r).contains("limiter idle"), "{}", note(&r));
}

#[test]
fn silence_is_left_alone_with_a_note() {
    let _one = one();
    let src = vec![0.0f32; SR as usize * 2 * 2];
    let (normalised, r) = wav(&src, 2.0, &module(OutputFormat::Wav, Some(-14.0)));
    let (plain, plain_r) = wav(&src, 2.0, &module(OutputFormat::Wav, None));
    assert!(normalised == plain, "unchanged bytes");
    assert!(note(&r).contains("silent, not normalised"), "{}", note(&r));
    assert!(!plain_r.notes.iter().any(|n| n.text.starts_with("Loudness:")), "Off adds no note");
}

#[test]
fn mono_is_measured_dual_mono() {
    // A mono export of a mix gets the gain of the stereo export of that mix. A small gain
    // (-24 -> -23 LUFS) keeps both on the plain-gain path, so the gain is the output / input ratio.
    let _one = one();
    let src = at_lufs(bursts(6.0, true), -24.0);
    let mut mono = module(OutputFormat::Wav, Some(-23.0));
    mono.audio_channels = 1;
    let mono_off = OutputModule { loudness: LoudnessNorm::default(), ..mono.clone() };
    let gain_db =
        |on: &[f32], off: &[f32]| 20.0 * (on.iter().map(|x| f64::from(x.abs())).sum::<f64>() / off.iter().map(|x| f64::from(x.abs())).sum::<f64>()).log10();
    let (stereo_on, stereo_r) = wav(&src, 6.0, &module(OutputFormat::Wav, Some(-23.0)));
    let (stereo_off, _) = wav(&src, 6.0, &module(OutputFormat::Wav, None));
    let (mono_on, mono_r) = wav(&src, 6.0, &mono);
    let (mono_plain, _) = wav(&src, 6.0, &mono_off);
    for r in [&stereo_r, &mono_r] {
        assert!(note(r).contains("limiter idle"), "{}", note(r));
    }
    let gs = gain_db(&samples(&stereo_on), &samples(&stereo_off));
    let gm = gain_db(&samples(&mono_on), &samples(&mono_plain));
    assert!((gs - gm).abs() <= 0.05, "stereo gain {gs} dB, mono {gm} dB");
    let i = measure(&samples(&mono_on), 1).integrated.expect("audible");
    assert!((i + 23.0).abs() <= 0.5, "mono integrated {i} LUFS (dual-mono)");
}

#[test]
fn the_gain_is_capped() {
    let _one = one();
    let src = at_lufs(bursts(4.0, false), -50.0);
    let (bytes, r) = wav(&src, 4.0, &module(OutputFormat::Wav, Some(-14.0)));
    let text = note(&r);
    assert!((noted_gain(&text) - 20.0).abs() < 1e-9, "{text}");
    assert!(text.contains("capped at +20.0 dB"), "{text}");
    let i = measure(&samples(&bytes), 2).integrated.expect("audible");
    assert!((i + 30.0).abs() <= 0.5, "-50 LUFS + 20 dB = {i} LUFS");
}

#[test]
fn normalised_exports_are_deterministic_across_pipeline_shapes() {
    let _one = one();
    let src = at_lufs(peaky(3.0), -26.0);
    let (p, cid) = project(3.0);
    let synth = Synth(Arc::new(src));
    for om in [module(OutputFormat::Wav, Some(-14.0)), module(OutputFormat::ProRes, Some(-14.0))] {
        let path = if om.format == OutputFormat::Wav { "d.wav" } else { "d.mov" };
        let reference = run(&p, cid, &synth, &om, path).0;
        assert_eq!(run(&p, cid, &synth, &om, path).0, reference, "{:?}: two runs differ", om.format);
        for (overlap, workers, serial_threads) in [(false, 0, None), (true, 1, None), (true, 3, None), (false, 0, Some(2))] {
            set_render_overlap(overlap);
            set_stream_workers(workers);
            let files = match serial_threads {
                Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(|| run(&p, cid, &synth, &om, path).0),
                None => run(&p, cid, &synth, &om, path).0,
            };
            set_render_overlap(true);
            set_stream_workers(0);
            assert!(files == reference, "{:?}: overlap {overlap}, workers {workers}, serial {serial_threads:?} differs", om.format);
        }
    }
}

/// With a Compressor (state carried across blocks) the movie's per-frame blocks and the WAV's
/// one-second blocks may differ in the last bits: within 1e-4.
#[test]
fn a_stateful_effect_stays_within_tolerance_across_block_sizes() {
    let _one = one();
    let src = at_lufs(bursts(3.0, false), -26.0);
    let (mut p, cid) = project(3.0);
    let spec = effectcraft_effects::find("ec.audio.compressor").expect("compressor");
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [16.0, 16.0]);
    p.next_id = next;
    p.comp_mut(cid).expect("comp").layers[0].props.sub_mut("effects").expect("effects").children.push(g.into());
    let synth = Synth(Arc::new(src));
    let wav_files = run(&p, cid, &synth, &module(OutputFormat::Wav, Some(-14.0)), "c.wav").0;
    let wav_samples = samples(&wav_files.iter().find(|(n, _)| n.ends_with(".wav")).expect("wav").1);
    let dir = out_dir("compressor");
    let mov = run(&p, cid, &synth, &module(OutputFormat::ProRes, Some(-14.0)), "c.mov").0;
    let mov_samples = decoded(&dir, "c.mov", &mov.iter().find(|(n, _)| n.ends_with(".mov")).expect("mov").1, wav_samples.len() / 2);
    let worst = wav_samples.iter().zip(&mov_samples).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst <= 1e-4, "largest difference {worst}");
}

#[test]
fn a_click_keeps_its_sample_with_and_without_normalisation() {
    let _one = one();
    const CLICK: usize = 48_000 + 123;
    let t = tone(330.0, 0.02);
    let src: Vec<f32> = (0..SR as usize * 3).flat_map(|i| if i == CLICK { [0.9f32, 0.9] } else { [t(i) as f32; 2] }).collect();
    let peak_at = |x: &[f32]| x.as_chunks::<2>().0.iter().enumerate().max_by(|a, b| a.1[0].abs().total_cmp(&b.1[0].abs())).map(|(i, _)| i);
    let (plain, _) = wav(&src, 3.0, &module(OutputFormat::Wav, None));
    let (normalised, r) = wav(&src, 3.0, &module(OutputFormat::Wav, Some(-14.0)));
    assert_eq!(peak_at(&samples(&plain)), Some(CLICK));
    assert_eq!(peak_at(&samples(&normalised)), Some(CLICK), "{}", note(&r));
    assert!(note(&r).contains("limiter active"), "the click needs the limiter: {}", note(&r));
}

#[test]
fn an_aac_movie_decodes_at_the_target() {
    let _one = one();
    let src = at_lufs(bursts(4.0, false), -30.0);
    let (p, cid) = project(4.0);
    let mut om = module(OutputFormat::H264, Some(-14.0));
    om.audio_format = AudioFormat::S16;
    let files = run(&p, cid, &Synth(Arc::new(src)), &om, "aac.mp4").0;
    let dir = out_dir("aac");
    let audio = decoded(&dir, "aac.mp4", &files.iter().find(|(n, _)| n.ends_with(".mp4")).expect("mp4").1, SR as usize * 4);
    let i = measure(&audio, 2).integrated.expect("the AAC track decodes");
    assert!((i + 14.0).abs() <= 0.5, "decoded AAC at {i} LUFS");
}

/// Automatic's restart on the software encoder after NVENC failed
/// mid-export writes the audio again from the start: the limiter starts over (no "out of order"
/// note) and the loudness note measures the written audio once, as an export without the failure.
#[test]
fn a_restart_after_nvenc_failed_mid_export_reports_the_loudness_once() {
    let _one = one();
    let src = Arc::new(at_lufs(peaky(4.0), -26.0));
    let (p, cid) = project(4.0);
    let mut om = module(OutputFormat::H264, Some(-18.5));
    om.audio_format = AudioFormat::S16;
    om.encoder = VideoEncoder::Auto;
    effectcraft_export::force_nvenc_unavailable(true); // software either way: no GPU needed
    let plain = run(&p, cid, &Synth(src.clone()), &om, "plain.mp4").1;
    effectcraft_export::force_nvenc_failure_after(Some(10));
    let restarted = run(&p, cid, &Synth(src), &om, "restarted.mp4").1;
    effectcraft_export::force_nvenc_failure_after(None);
    effectcraft_export::force_nvenc_unavailable(false);
    let texts: Vec<&str> = restarted.notes.iter().map(|n| n.text.as_str()).collect();
    assert!(texts.iter().any(|t| t.contains("failed mid-export")), "it restarted: {texts:?}");
    assert!(!texts.iter().any(|t| t.contains("out of order")), "{texts:?}");
    assert!(note(&plain).contains("limiter active") && !note(&plain).contains("limiter active 0.0 %"), "{}", note(&plain));
    assert_eq!(note(&restarted), note(&plain));
}

#[test]
fn cancel_during_the_analysis_stops_within_a_block() {
    let _one = one();
    let dir = out_dir("cancel");
    let src = at_lufs(bursts(20.0, false), -30.0);
    let (p, cid) = project(20.0);
    let synth = Synth(Arc::new(src));
    let om = module(OutputFormat::Wav, Some(-14.0));
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let path = dir.join("cancel.wav").to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &synth,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path,
        sink: None,
        nested_switches: true,
        options: JobOptions::default(),
    };
    let mut calls = vec![];
    let r = export(&job, &mut |pr| {
        calls.push(pr.stage);
        calls.len() < 2
    });
    assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
    assert_eq!(calls, vec![None, Some("analyzing loudness")], "the first analysis block's callback stops it");
    assert!(!Path::new(&path).exists(), "no file is left");
}

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/loudness").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// `n` decoded stereo frames of an exported file, through the footage path.
fn decoded(dir: &Path, name: &str, bytes: &[u8], n: usize) -> Vec<f32> {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    let pool = effectcraft_media::MediaPool::new();
    FootageSource::audio(&pool, ItemId(1), &f, Tick::ZERO, n, SR).expect("audio")
}

/// Render Settings ▸ Effects All Off bypasses a bus's effects (the export turns every
/// layer's Effects switch off, bus layers included): a comp with a limiting master bus exports
/// exactly the no-bus mix, and with Current settings it doesn't.
#[test]
fn effects_all_off_bypasses_bus_effects() {
    let _one = one();
    let seconds = 2.0;
    let src = Synth(Arc::new(peaky(seconds)));
    let om = module(OutputFormat::Wav, None);
    let (plain, plain_id) = project(seconds);
    let (mut bussed, bus_id) = project(seconds);
    let mut comp = bussed.comp(bus_id).expect("comp").clone();
    let mut bus = build::layer(&mut bussed, &comp, "Master Audio", LayerSource::Null, (16, 16), None);
    bus.audio_bus = Some(effectcraft_project::audio_mix::AudioBus::Master);
    let mut next = bussed.next_id;
    bus.props.children.push(build::audio(&mut build::Ids(&mut next)).into());
    let spec = effectcraft_effects::find("ec.audio.limiter").expect("limiter");
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [16.0, 16.0]);
    bussed.next_id = next;
    g.prop_mut("ceiling").expect("ceiling").value = effectcraft_keyframe::Value::Scalar(-20.0);
    bus.props.sub_mut("effects").expect("effects").children.push(g.into());
    comp.layers.push(bus);
    if let Some(ItemKind::Comp(c)) = bussed.items.get_mut(&bus_id).map(|i| &mut i.kind) {
        *c = Arc::new(comp);
    }
    let all_off = RenderSettings { time_span: TimeSpan::LengthOfComp, effects: effectcraft_export::render_queue::EffectsMode::AllOff, ..Default::default() };
    let wav_of = |p: &Project, cid: ItemId, s: &RenderSettings| {
        let (files, _) = run_settings(p, cid, &src, &om, "out.wav", s);
        samples(&files.into_iter().find(|(n, _)| n.ends_with(".wav")).expect("a WAV").1)
    };
    let current = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let dry = wav_of(&plain, plain_id, &current);
    assert_eq!(wav_of(&bussed, bus_id, &all_off), dry, "Effects All Off: the bus's limiter is bypassed");
    assert_ne!(wav_of(&bussed, bus_id, &current), dry, "with Current settings the limiter runs");
}

/// A WAV / AIFF is the audio, so Audio Output Off (or
/// Auto over a silent comp) doesn't turn the file's sound or its Loudness off.
#[test]
fn a_wav_with_audio_output_off_is_still_normalised() {
    let _one = one();
    let src = at_lufs(bursts(8.0, false), -30.0);
    for audio in [AudioOutput::Off, AudioOutput::Auto] {
        let mut om = module(OutputFormat::Wav, Some(-14.0));
        om.audio = audio;
        let (bytes, r) = wav(&src, 8.0, &om);
        let out = samples(&bytes);
        assert_eq!(out.len(), src.len(), "{audio:?}: the sound is written");
        let i = measure(&out, 2).integrated.expect("audible");
        assert!((i + 14.0).abs() <= 0.5, "{audio:?}: integrated {i} LUFS (target -14)");
        assert!(note(&r).contains("(target -14.0)"), "{audio:?}");
    }
}

/// Footage whose audio is a function of the sample index at any rate:
/// speech-like noise bursts (`peaky`: short 2 kHz bursts over a quiet floor) times `gain`.
struct AnyRate {
    gain: f64,
    peaky: bool,
}

impl FootageSource for AnyRate {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let i0 = start.to_units_floor(i64::from(rate));
        let r = f64::from(rate);
        let white = |n: i64, c: u64| {
            let mut x = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 32;
            (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let n = i0 + i;
                    let t = n as f64 / r;
                    let [l, rr] = if self.peaky {
                        let burst = t.rem_euclid(0.25) < 0.003;
                        let b = if burst { (t * std::f64::consts::TAU * 2_000.0).sin() } else { 0.0 };
                        [white(n, 1) * 0.02 + b, white(n, 1) * 0.02 + b * 0.9]
                    } else {
                        let on = t.rem_euclid(0.45) < 0.3;
                        let tone = (t * std::f64::consts::TAU * 220.0).sin() * 0.05;
                        [if on { white(n, 1) * 0.3 } else { 0.0 } + tone, if on { white(n, 2) * 0.3 } else { 0.0 } + tone]
                    };
                    [(l * self.gain) as f32, (rr * self.gain) as f32]
                })
                .collect(),
        )
    }
}

/// The target and the ceiling hold at every written rate and in mono and
/// stereo, on the plain-gain path and through the limiter (the other tests are all 48 kHz).
#[test]
fn every_rate_and_layout_reaches_the_target_and_holds_the_ceiling() {
    let _one = one();
    let seconds = 4.0;
    let (p, cid) = project(seconds);
    for rate in [22_050u32, 44_100, 48_000, 96_000] {
        for channels in [1u16, 2] {
            // (signal, level before, target): bursts -30 → -16 (a gain the plain path or a light
            // limiter takes), loud bursts -10 → -16 (pure gain down), peaky -30 → about -18 (the limiter; about -17.6 mono / -18.0 stereo is the most this signal reaches under a -1 dBTP ceiling).
            // Mono (dual-mono) peaks 0.3 dB lower against its loudness than stereo.
            let peaky_target = if channels == 1 { -18.0 } else { -18.3 };
            for (peaky, before, target) in [(false, -30.0, -16.0), (false, -10.0, -16.0), (true, -30.0, peaky_target)] {
                let mut om = module(OutputFormat::Wav, None);
                om.audio_sample_rate = rate;
                om.audio_channels = channels as u8;
                let measure_at = |x: &[f32]| {
                    let mut m = LoudnessMeter::new(rate, channels, channels == 1).expect("meter");
                    m.push(x);
                    m.snapshot()
                };
                let wav_of = |src: &AnyRate, om: &OutputModule| {
                    let (files, r) = run(&p, cid, src, om, "rate.wav");
                    (samples(&files.into_iter().find(|(n, _)| n.ends_with(".wav")).expect("a WAV").1), r)
                };
                let raw = measure_at(&wav_of(&AnyRate { gain: 1.0, peaky }, &om).0).integrated.expect("audible");
                let src = AnyRate { gain: 10f64.powf((before - raw) / 20.0), peaky };
                om.loudness = LoudnessNorm { mode: LoudnessMode::Target(target), ..LoudnessNorm::default() };
                let (out, r) = wav_of(&src, &om);
                assert_eq!(out.len(), (seconds * f64::from(rate)) as usize * usize::from(channels));
                let m = measure_at(&out);
                let what = format!("{rate} Hz, {channels} ch, peaky {peaky}, {before} -> {target}: {}", note(&r));
                let i = m.integrated.expect("audible");
                assert!((i - target).abs() <= 0.5, "integrated {i} LUFS; {what}");
                let tp = m.true_peak.expect("peak");
                assert!(tp <= -1.0 + 0.1, "true peak {tp} dBTP; {what}");
                if peaky {
                    assert!(note(&r).contains("limiter active") && !note(&r).contains("active 0.0 %"), "the limiter works: {what}");
                } else if before > target {
                    assert!(note(&r).contains("limiter idle"), "{what}");
                }
            }
        }
    }
}
