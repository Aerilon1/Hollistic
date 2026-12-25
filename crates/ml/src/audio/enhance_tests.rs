//! The `enhance` command: parameters, planning, the chains around stand-in
//! networks (plain tests), and the real networks through the worker's own session options
//! (`--ignored`, they need the installed models, the spikes' fixtures in `..\model-export`, ONNX
//! Runtime and, for the timing, CUDA):
//! `cargo test -p effectcraft-ml --profile gate --features cuda --lib audio::enhance -- --ignored --nocapture --test-threads 1`

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, Event, Message};

use super::*;
use crate::config::Config;
use crate::memory::Bucket;
use crate::testutil::{engine, spec, temp};

fn params(json: &str) -> EnhanceParams {
    serde_json::from_str(json).unwrap()
}

fn cmd(line: &str) -> Command {
    match Message::parse(line) {
        Ok(Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    }
}

fn tone(frames: usize, rate: u32, hz: f32) -> Vec<f32> {
    (0..frames).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.3).collect()
}

#[test]
fn the_engine_defaults_to_sidon_and_unknown_ones_are_refused() {
    assert_eq!(engine_of(&params(r#"{"input":"a.wav","output":"b.wav"}"#)).unwrap(), "sidon");
    assert_eq!(engine_of(&params(r#"{"input":"a.wav","output":"b.wav","engine":" clearvoice "}"#)).unwrap(), "clearvoice");
    assert_eq!(engine_of(&params(r#"{"input":"a.wav","output":"b.wav","engine":""}"#)).unwrap(), "sidon");
    let Err(JobError::Failed(ErrorKind::BadRequest, why)) = engine_of(&params(r#"{"input":"a.wav","output":"b.wav","engine":"nope"}"#)) else { panic!() };
    assert!(why.contains("sidon, clearvoice"), "{why}");
}

/// The wire form: an old host's request without options, and the camelCase reply.
#[test]
fn the_protocol_round_trips() {
    let Command::Enhance(p) = cmd(r#"{"id":1,"cmd":"enhance","input":"a.wav","output":"b.wav","engine":"clearvoice","denoise":false}"#) else { panic!() };
    assert_eq!((p.denoise, p.restore, p.engine.as_deref()), (Some(false), None, Some("clearvoice")));
    assert_eq!(Command::Enhance(p.clone()).family(), effectcraft_ml_protocol::Family::Speech);
    assert!(effectcraft_ml_protocol::Command::NAMES.contains(&"enhance"));
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(v, serde_json::json!({"input":"a.wav","output":"b.wav","engine":"clearvoice","denoise":false}));
    let r: EnhanceReply =
        serde_json::from_value(serde_json::json!({"output":"b.wav","seconds":1.5,"rate":48000,"engine":"sidon","stages":["sidon"],"device":"cuda"})).unwrap();
    assert_eq!((r.rate, r.stages.as_slice()), (48_000, ["sidon".to_string()].as_slice()));
}

/// The registry rows are the installed files (sizes and hashes of `audio/clearvoice` and
/// `audio/sidon`), installed by hand, and every id `enhance` loads has one.
#[test]
fn the_rows_are_pinned_and_every_model_has_one() {
    let r = crate::models::Registry::builtin();
    let want = [
        (CV_SE, "audio/clearvoice/mossformer2_se_48k.onnx", "Apache-2.0", 227_975_208, "d9c5c7b6a2389e20d63b990f5333719b4716fd7f2d32b48321691c9ffbbf1218"),
        (CV_SR, "audio/clearvoice/mossformer2_sr_48k.onnx", "Apache-2.0", 445_487_845, "a04ddadb7e9a43dc2a2b2536ddaea9459cffc4128c9375b14ad4776e0121844f"),
        (SIDON_FE, "audio/sidon/sidon_fe.onnx", "unverified", 795_637_047, "00811dda406657fea9f7374e171001cf06f3d99fd1ff982f2d3260a592b98e1f"),
        (SIDON_DEC, "audio/sidon/sidon_dec.onnx", "unverified", 209_854_925, "9517b3ee216130824de53b63bd2a3f979311af8a2a8edb86fe34a8e2d3384d8b"),
    ];
    for (id, file, licence, size, sha) in want {
        let s = r.get(id).unwrap_or_else(|| panic!("{id} is built in"));
        assert_eq!(crate::models::invalid(s), None);
        assert_eq!((s.file.as_str(), s.licence.as_str(), s.size, s.sha256.as_str(), s.source.as_deref()), (file, licence, size, sha, None), "{id}");
    }
    let mut advertised: Vec<&str> =
        effectcraft_ml_protocol::ENHANCE_SIDON_MODELS.iter().chain(effectcraft_ml_protocol::ENHANCE_CLEARVOICE_MODELS).copied().collect();
    let mut loaded = MODEL_IDS.to_vec();
    advertised.sort_unstable();
    loaded.sort_unstable();
    assert_eq!(advertised, loaded, "the ids the host checks are the ids enhance loads");
    for id in MODEL_IDS {
        assert!(want.iter().any(|w| w.0 == id), "{id}: enhance loads a model without a row");
    }
}

#[test]
fn session_options_follow_the_networks() {
    assert!(tuning(CV_SR).tf32 && !tuning(CV_SE).tf32, "restore runs TF32, denoise doesn't need it");
    assert_eq!(tuning(SIDON_FE), onnx::FRAME_ARENA);
    assert_eq!(tuning(SIDON_DEC), onnx::FRAME_ARENA);
    assert!(!tuning(SIDON_FE).tf32, "Sidon's parity with the bridge is with TF32 off (2720)");
}

#[test]
fn a_request_plans_the_networks_of_its_engine_and_stages() {
    let r = crate::models::Registry::builtin();
    let planned = |json: &str| planned(&r, &params(json));
    assert_eq!(planned(r#"{"input":"a","output":"b"}"#), [SIDON_FE, SIDON_DEC]);
    assert_eq!(planned(r#"{"input":"a","output":"b","engine":"clearvoice"}"#), [CV_SE, CV_SR]);
    assert_eq!(planned(r#"{"input":"a","output":"b","engine":"clearvoice","restore":false}"#), [CV_SE]);
    assert_eq!(planned(r#"{"input":"a","output":"b","engine":"clearvoice","denoise":false}"#), [CV_SR]);
    assert!(planned(r#"{"input":"a","output":"b","engine":"clearvoice","denoise":false,"restore":false}"#).is_empty());
    assert!(planned(r#"{"input":"a","output":"b","engine":"nope"}"#).is_empty());
    // A registry without the rows plans nothing (the job fails at once with its hint).
    assert!(super::planned(&crate::models::Registry::default(), &params(r#"{"input":"a","output":"b"}"#)).is_empty());
}

/// The review fix, again here: the first job is planned from the dip measured on the 5060 Ti
/// (Sidon 8.8 GB, ClearVoice 2.0 GB), not from the files (1 GB, 0.7 GB); the cost table's peak
/// replaces it once there is one.
#[test]
fn the_first_job_plans_its_measured_dip_not_its_file() {
    let specs = vec![spec(SIDON_FE, b"fe"), spec(SIDON_DEC, b"dec"), spec(CV_SE, b"se"), spec(CV_SR, b"sr")];
    let (e, _) = engine(Config::default(), specs);
    let sidon = cmd(r#"{"id":1,"cmd":"enhance","input":"a.wav","output":"b.wav"}"#);
    let cv = cmd(r#"{"id":2,"cmd":"enhance","input":"a.wav","output":"b.wav","engine":"clearvoice"}"#);
    assert_eq!(crate::plan::plan(&e, &sidon).map(|p| p.need), Some(FIRST_NEED_SIDON));
    assert_eq!(crate::plan::plan(&e, &cv).map(|p| p.need), Some(FIRST_NEED_CLEARVOICE));
    const { assert!(FIRST_NEED_SIDON >= 8_800_000_000 && FIRST_NEED_CLEARVOICE >= 2_000_000_000) };
    // A measured peak replaces the guess; a different stage set is its own key.
    let both = vec![CV_SE.to_string(), CV_SR.to_string()];
    e.note_peak_for_tests(&both, Bucket::One, 1_000_000_000);
    let need = crate::plan::plan(&e, &cv).map(|p| p.need).unwrap();
    assert_eq!(need, e.expected_cost(CV_SE) + e.expected_cost(CV_SR) + 1_000_000_000);
    let denoise_only = cmd(r#"{"id":3,"cmd":"enhance","input":"a.wav","output":"b.wav","engine":"clearvoice","restore":false}"#);
    assert_eq!(crate::plan::plan(&e, &denoise_only).map(|p| p.need), Some(FIRST_NEED_CLEARVOICE));
    // Nothing to load (no rows): nothing guessed.
    let (e, _) = engine(Config::default(), vec![]);
    assert_eq!(crate::plan::plan(&e, &sidon).map(|p| p.need), Some(0));
}

/// The chunk a room fits: 96 s with the 16 GB card's ~14 GB, 48 s with a 6 GB
/// card's ~4.9 GB, and 48 s below that too (the shortest: a 4 GB card's ~3.1 GB is short of it).
#[test]
fn the_chunk_follows_the_room() {
    const GIB: u64 = 1 << 30;
    let room = |total: u64| crate::memory::Budget::Permille(850).bytes(total) - crate::memory::MARGIN;
    assert_eq!(budget_level(room(17_094_475_776)), 0);
    assert_eq!(budget_level(room(12 * GIB)), 0);
    assert_eq!(budget_level(room(8 * GIB)), 1);
    assert_eq!(budget_level(room(6 * GIB)), 1);
    assert_eq!(budget_level(room(4 * GIB)), 1);
    assert_eq!(budget_level(0), 1);
    assert!(SIDON_NEED.windows(2).all(|w| w[0] > w[1]));
    assert_eq!(crate::plan::level_label("enhance", 0), "96 s chunks");
    assert_eq!(crate::plan::level_label("enhance", 1), "48 s chunks");
    assert_eq!(crate::plan::level_label("enhance", 2), "48 s chunks", "no level past the last");
}

fn wav(dir: &Path, name: &str, x: &[f32], rate: u32) -> String {
    let p = dir.join(name);
    write_wav_f32(&p, x, rate).unwrap();
    p.to_string_lossy().into_owned()
}

/// Bad requests answer `bad_request` at once, before any model loads (the test engine has no
/// ONNX Runtime): an unknown engine, a clip under 0.25 s, a file that isn't a WAV.
#[test]
fn bad_requests_fail_before_anything_loads() {
    let dir = temp("enhance-bad");
    let (e, buf) = engine(Config::default(), vec![]);
    let run = |id: u64, p: EnhanceParams| {
        let job = e.register(id).unwrap();
        e.run(&job, Command::Enhance(p));
        match buf.events().pop() {
            Some(Event::Error(f)) => (f.kind, f.error),
            other => panic!("{other:?}"),
        }
    };
    let ok = wav(&dir, "ok.wav", &tone(48_000, 48_000, 300.0), 48_000);
    let short = wav(&dir, "short.wav", &tone(11_000, 44_100, 300.0), 44_100);
    let out = dir.join("out.wav").to_string_lossy().into_owned();
    let p = |input: &str, engine: Option<&str>| EnhanceParams {
        input: input.into(),
        output: out.clone(),
        engine: engine.map(str::to_string),
        denoise: None,
        restore: None,
        chunks: None,
        chunk: None,
    };
    let (kind, why) = run(1, p(&ok, Some("nope")));
    assert_eq!(kind, ErrorKind::BadRequest, "{why}");
    let (kind, why) = run(2, p(&short, None));
    assert!(kind == ErrorKind::BadRequest && why.contains("too short") && why.contains("0.25"), "{kind:?} {why}");
    let (kind, _) = run(3, p(&dir.join("missing.wav").to_string_lossy(), None));
    assert_eq!(kind, ErrorKind::BadRequest);
    // Exactly 0.25 s passes the length check.
    let quarter = Audio { rate: 48_000, channels: 1, samples: vec![0.0; 12_000] };
    assert!(check_length(&quarter).is_ok());
    assert!(check_length(&Audio { rate: 48_000, channels: 1, samples: vec![0.0; 11_999] }).is_err());
    assert!(!out.is_empty() && !Path::new(&out).exists(), "nothing written");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A unit mask and a silent generator.
struct Unit;

impl clearvoice::Networks for Unit {
    fn mask(&self, _feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok(vec![1.0; frames * clearvoice::SE_BINS])
    }
    fn restore(&self, _mel: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok(vec![0.0; frames * clearvoice::SR_HOP])
    }
}

/// ClearVoice at another rate and with two channels: the channels are averaged and the result is
/// 48 kHz of the same duration.
#[test]
fn clearvoice_resamples_and_averages_the_channels() {
    let frames = 44_100 + 333;
    let (l, r) = (tone(frames, 44_100, 440.0), tone(frames, 44_100, 440.0));
    let samples: Vec<f32> = l.iter().zip(&r).flat_map(|(a, b)| [*a, -*b]).collect();
    let audio = Audio { rate: 44_100, channels: 2, samples };
    let mut seen = vec![];
    let y = run_clearvoice(&audio, &Unit, true, false, 1, &mut |f| {
        seen.push(f);
        Ok(())
    })
    .unwrap();
    // Opposite channels cancel.
    assert!(y.iter().all(|v| v.abs() < 1e-6), "mean of L and -L");
    assert!(y.len().abs_diff((frames as f64 * 48_000.0 / 44_100.0).round() as usize) <= 1, "{}", y.len());
    assert!(seen.windows(2).all(|w| w[0] <= w[1]) && seen.last() == Some(&1.0));
    let r = run_clearvoice(&audio, &Unit, true, true, 1, &mut |_| Err(JobError::Cancelled));
    assert!(matches!(r, Err(JobError::Cancelled)));
    let short = Audio { rate: 44_100, channels: 1, samples: vec![0.0; 100] };
    assert!(run_clearvoice(&short, &Unit, true, true, 1, &mut |_| Ok(())).is_err());
}

/// An encoder that writes its frame index into each row, a decoder that reports the frame of
/// every sample (`DECODER_TRIM` short, like Sidon's).
struct Probe;

impl sidon::Networks for Probe {
    fn encode(&self, _feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok((0..frames * HIDDEN).map(|i| (i / HIDDEN) as f32).collect())
    }
    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok((0..frames * sidon::UPSAMPLE - sidon::DECODER_TRIM).map(|s| hidden[s / sidon::UPSAMPLE]).collect())
    }
}

/// The result is in step with the input: exactly `⌊48000 / rate · n⌋` samples, no sample
/// lost at the join of two chunks (the bridge lost 26 there and 986 at the end), and the front's
/// delay is off. The bridge's framing is kept for comparison.
#[test]
fn sidon_keeps_the_inputs_length_and_loses_no_sample_at_a_join() {
    use sidon::Framing;
    let n = 100 * 48_000;
    let x = tone(n, 48_000, 200.0);
    let audio = Audio { rate: 48_000, channels: 1, samples: x.clone() };
    let y = run_sidon(&audio, &Probe, &mut |_| Ok(())).unwrap();
    assert_eq!(y.len(), n);
    // Chunk 1 keeps 4799 whole frames; the carried frame 4799 follows at once.
    let join = 4799 * sidon::UPSAMPLE - sidon::DELAY;
    assert_eq!((y[join - 1], y[join], y[join + sidon::UPSAMPLE - 1], y[join + sidon::UPSAMPLE]), (4798.0, 4799.0, 4799.0, 0.0));
    // The samples before the join: whole frames, in order, the first `DELAY` samples gone.
    assert!(y[..join].windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1.0));
    assert_eq!(y[0], 0.0);
    // The bridge's framing: its own lengths (986 + 26 short).
    let b = sidon::enhance_framed(&x, 48_000, &Probe, Framing::Bridge, &mut |_| Ok(())).unwrap();
    assert!(n - b.len() >= 986 + 26 && n - b.len() < 986 + 26 + 3 * 320, "{}", n - b.len());
    // 44.1 kHz: ⌊48000 / 44100 · n⌋, whatever the rounding.
    let x = tone(44_100 + 5, 44_100, 300.0);
    let y = run_sidon(&Audio { rate: 44_100, channels: 1, samples: x }, &Probe, &mut |_| Ok(())).unwrap();
    assert_eq!(y.len(), 48_005);
    const { assert!(sidon::DELAY < sidon::UPSAMPLE) };
}

// ---- live: the installed models, the worker's own session options ---------------------------------------------

fn spike(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export").join(name)
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The shared ONNX Runtime engine when it and the models `ids` are there.
fn live_engine(ids: &[&str]) -> Option<std::sync::Arc<Engine>> {
    let e = crate::vision::tests::ort_engine()?;
    for id in ids {
        if let Err(err) = e.require(id) {
            eprintln!("skipped: {err:?}");
            return None;
        }
    }
    Some(e)
}

/// SI-SDR of `est` against `reference` (dB).
fn si_sdr(est: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(est.len(), reference.len());
    let dot: f64 = est.iter().zip(reference).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let energy: f64 = reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().max(1e-12);
    let a = dot / energy;
    let (mut s, mut e) = (0.0, 0.0);
    for (x, r) in est.iter().zip(reference) {
        let t = a * f64::from(*r);
        s += t * t;
        e += (f64::from(*x) - t).powi(2);
    }
    10.0 * (s / e.max(1e-30)).log10()
}

/// The loudness envelope (|x| averaged over 5 ms, mean removed).
fn envelope(x: &[f32]) -> Vec<f64> {
    let w = 240;
    let mut cum = vec![0.0f64; x.len() + 1];
    for (i, v) in x.iter().enumerate() {
        cum[i + 1] = cum[i] + f64::from(v.abs());
    }
    let env: Vec<f64> = (0..x.len()).map(|i| (cum[(i + w / 2).min(x.len())] - cum[i.saturating_sub(w / 2)]) / w as f64).collect();
    let mean = env.iter().sum::<f64>() / env.len().max(1) as f64;
    env.into_iter().map(|v| v - mean).collect()
}

/// How many samples `out` runs behind `input` (both 48 kHz) over input samples `a..b`: the lag
/// of the best envelope correlation within -1 ... 30 ms.
fn lag(out: &[f32], input: &[f32], a: usize, b: usize) -> i64 {
    let b = b.min(input.len()).min(out.len().saturating_sub(1500));
    let ein = envelope(&input[a..b]);
    let eout = envelope(&out[a.saturating_sub(48)..(b + 1500).min(out.len())]);
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let nin = norm(&ein);
    let mut best = (f64::MIN, 0i64);
    for l in -48i64..=1440 {
        let start = 48 + l;
        if start < 0 {
            continue;
        }
        let seg = &eout[start as usize..start as usize + ein.len()];
        let c = ein.iter().zip(seg).map(|(x, y)| x * y).sum::<f64>() / (nin * norm(seg));
        if c > best.0 {
            best = (c, l);
        }
    }
    best.1
}

/// Calibration and check of [`sidon::DELAY`]: the voice sits `DELAY` samples behind the input in
/// the bridge's framing (about 7 ms), and in step with it in ours; in the second chunk of a long
/// clip too (the bridge lost 26 samples at the join: ours loses none). Needs the exports, the
/// voice fixtures.
#[test]
#[ignore = "needs the installed Sidon models, the 2720 fixtures and ONNX Runtime"]
fn live_alignment() {
    use sidon::Framing;
    let Some(e) = live_engine(&[SIDON_FE, SIDON_DEC]) else { return };
    let nets = SidonNets { fe: load(&e, SIDON_FE).unwrap(), dec: load(&e, SIDON_DEC).unwrap() };
    let dir = spike("sidon/fixtures");
    if !dir.is_dir() {
        eprintln!("skipped: no {}", dir.display());
        return;
    }
    let mut worst_bridge = (i64::MAX, i64::MIN);
    for name in ["noisy", "band", "clean", "long"] {
        let x = read_f32(&dir.join(format!("{name}_in.f32")));
        let rate: u32 = std::fs::read_to_string(dir.join(format!("{name}_in.rate"))).unwrap().trim().parse().unwrap();
        let input = resample(&x, rate, 48_000);
        let aligned = sidon::enhance(&x, rate, &nets, &mut |_| Ok(())).unwrap();
        let bridge = sidon::enhance_framed(&x, rate, &nets, Framing::Bridge, &mut |_| Ok(())).unwrap();
        let n_out = (48_000.0 / f64::from(rate) * x.len() as f64) as usize;
        assert_eq!(aligned.len(), n_out, "{name}: the input's length");
        // Regions: the first ten seconds; for the long clip also the end (the second chunk).
        let mut regions = vec![(48_000usize, input.len().min(11 * 48_000))];
        if name == "long" {
            regions.push((97 * 48_000, input.len().min(100 * 48_000 - 48_000)));
        }
        for (k, (a, b)) in regions.iter().enumerate() {
            let (lb, la) = (lag(&bridge, &input, *a, *b), lag(&aligned, &input, *a, *b));
            eprintln!("{name} region {k}: bridge lag {lb} samples ({:.2} ms), aligned lag {la} ({:.2} ms)", lb as f64 / 48.0, la as f64 / 48.0);
            worst_bridge = (worst_bridge.0.min(lb), worst_bridge.1.max(lb));
            assert!(la.abs() <= 24, "{name} region {k}: {la} samples behind the input");
        }
        // The shifted bridge is the reference: `ours[i] = bridge[i + DELAY]`, and `DELAY − 26` after the join.
        let first_chunk = if name == "long" { 4799 * sidon::UPSAMPLE - sidon::DELAY } else { usize::MAX };
        let reference: Vec<f32> = (0..aligned.len())
            .map(|i| {
                let off = if i < first_chunk { sidon::DELAY } else { sidon::DELAY - sidon::DECODER_TRIM };
                bridge.get(i + off).copied().unwrap_or(0.0)
            })
            .collect();
        let covered = bridge.len() - sidon::DELAY;
        // The bridge lost 26 samples at its join, so it has no counterpart for the samples around
        // it: those (a few hundred) are compared to nothing, and counted.
        let join = first_chunk.min(covered);
        let guard = 600;
        let off_join = |i: usize| i.abs_diff(join) > guard;
        let bad: Vec<usize> = (0..covered).filter(|i| (aligned[*i] - reference[*i]).abs() > 1e-4).collect();
        let outside: Vec<usize> = bad.iter().copied().filter(|i| off_join(*i)).collect();
        eprintln!(
            "{name}: {} samples differ by more than 1e-4 ({} outside +-{guard} of the join at {join}; first {:?}, last {:?})",
            bad.len(),
            outside.len(),
            bad.first(),
            bad.last()
        );
        let (a, r): (Vec<f32>, Vec<f32>) = (0..covered).filter(|i| off_join(*i)).map(|i| (aligned[i], reference[i])).unzip();
        let db = si_sdr(&a, &r);
        eprintln!("{name}: aligned vs the shifted bridge-framed run (same networks): SI-SDR {db:.1} dB over {} samples", a.len());
        assert!(db >= 90.0, "{name}: {db:.1} dB");
    }
    eprintln!("bridge lag over every region: {} ... {} samples (DELAY = {})", worst_bridge.0, worst_bridge.1, sidon::DELAY);
}

/// The command end to end through the worker's own options: both engines write 48 kHz float mono
/// WAVs of the input's duration; a Sidon job comes back in step with the input.
#[test]
#[ignore = "needs the installed enhancement models, the spikes' fixtures and ONNX Runtime"]
fn live_the_command_writes_48k_mono() {
    let Some(e) = live_engine(&MODEL_IDS) else { return };
    let dir = temp("enhance-live");
    let clip = spike("clearvoice/fixtures/noisy_in.f32");
    if !clip.is_file() {
        eprintln!("skipped: no {}", clip.display());
        return;
    }
    let x = read_f32(&clip);
    let input = wav(&dir, "in.wav", &x, 48_000);
    for (i, (engine, denoise, restore)) in
        [("sidon", None, None), ("clearvoice", Some(true), Some(true)), ("clearvoice", Some(true), Some(false))].into_iter().enumerate()
    {
        let output = dir.join(format!("out{i}.wav")).to_string_lossy().into_owned();
        let job = e.register(100 + i as u64).unwrap();
        let t = Instant::now();
        let r = enhance(
            &e,
            &job,
            &EnhanceParams { input: input.clone(), output: output.clone(), engine: Some(engine.into()), denoise, restore, chunks: None, chunk: None },
        )
        .unwrap();
        eprintln!("{engine} {denoise:?}/{restore:?}: {:.2} s on {} -> {:?}", t.elapsed().as_secs_f64(), r.device, r.stages);
        let back = read_wav(Path::new(&output)).unwrap();
        assert_eq!((back.rate, back.channels, back.samples.len()), (48_000, 1, x.len()));
        assert!(back.samples.iter().all(|v| v.is_finite()) && back.samples.iter().any(|v| v.abs() > 0.01));
        assert_eq!((r.rate, r.engine.as_str()), (48_000, engine));
    }
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cancel mid-job returns within two seconds, for both engines, and leaves no output behind
/// (plan item 7). The one-minute clip keeps each job busy for far longer than the cancel's wait.
#[test]
#[ignore = "needs the installed enhancement models, the spikes' fixtures and ONNX Runtime"]
fn live_a_cancel_returns_within_two_seconds() {
    let Some(e) = live_engine(&MODEL_IDS) else { return };
    let clip = spike("clearvoice/fixtures/minute_in.f32");
    if !clip.is_file() {
        eprintln!("skipped: no {}", clip.display());
        return;
    }
    let dir = temp("enhance-cancel");
    let input = wav(&dir, "minute.wav", &read_f32(&clip), 48_000);
    for (i, engine) in ["clearvoice", "sidon"].into_iter().enumerate() {
        // Warm: the sessions exist, so the cancel lands in the work, not in the load.
        let warm = e.register(200 + 10 * i as u64).unwrap();
        let tiny = wav(&dir, "tiny.wav", &read_f32(&clip)[..96_000], 48_000);
        let p = |input: &str, out: &str| EnhanceParams {
            input: input.into(),
            output: out.into(),
            engine: Some(engine.into()),
            denoise: None,
            restore: None,
            chunks: None,
            chunk: None,
        };
        enhance(&e, &warm, &p(&tiny, &dir.join("warm.wav").to_string_lossy())).unwrap();
        let out = dir.join(format!("cancelled-{engine}.wav")).to_string_lossy().into_owned();
        let id = 201 + 10 * i as u64;
        let job = e.register(id).unwrap();
        let (input2, out2, e2) = (input.clone(), out.clone(), e.clone());
        let t = std::thread::spawn(move || enhance(&e2, &job, &p(&input2, &out2)));
        std::thread::sleep(Duration::from_millis(1500));
        let asked = Instant::now();
        e.cancel(id);
        let r = t.join().unwrap();
        let took = asked.elapsed();
        eprintln!("{engine}: cancelled after {:.2} s", took.as_secs_f64());
        assert!(matches!(r, Err(JobError::Cancelled)), "{r:?}");
        assert!(took < Duration::from_secs(2), "{took:?}");
        assert!(!Path::new(&out).exists());
    }
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `preload` opens the networks with their own options, and the job after it finds them there:
/// ClearVoice's sessions take 12-14 s to build, so a first job after the engine is picked does
/// not wait for them.
#[test]
#[ignore = "needs the installed enhancement models and ONNX Runtime"]
fn live_preload_opens_the_sessions_ahead_of_the_job() {
    let Some(e) = live_engine(&[CV_SE, CV_SR]) else { return };
    let job = e.register(300).unwrap();
    let t = Instant::now();
    let r = crate::preload::preload(&e, &job, &effectcraft_ml_protocol::PreloadParams { models: vec![CV_SE.into(), CV_SR.into()] }).unwrap();
    eprintln!("preload: {:.2} s: loaded {:?} already {:?} failed {:?}", t.elapsed().as_secs_f64(), r.loaded, r.already, r.failed);
    assert!(r.failed.is_empty(), "{:?}", r.failed);
    let t = Instant::now();
    let nets = ClearNets::load(&e, true, true).unwrap();
    eprintln!("opening them for a job after the preload: {:.3} s ({})", t.elapsed().as_secs_f64(), nets.provider());
    assert!(t.elapsed() < Duration::from_secs(1), "the job reopened the sessions");
    assert!(Arc::ptr_eq(nets.sr.as_ref().unwrap(), &load(&e, CV_SR).unwrap()));

    crate::testutil::assert_no_lock_violations(&e);
}

/// A cold ClearVoice job without the preload (the CLI, a batch) opens its
/// sessions from the optimised copies: a 2 s clip (one window, both networks) comes back in under
/// 3/4 of the time the two sessions take to build from the exports alone, measured in the same run
/// (the machine's load moves both). The preload stays (the test above). the
/// copies are in the engine's cache folder, none next to the exports, and a cut-short copy is
/// rebuilt, not opened.
#[test]
#[ignore = "needs the installed ClearVoice models, the spike's fixtures and ONNX Runtime"]
fn live_a_cold_clearvoice_job_opens_the_optimised_copies() {
    let Some(e) = live_engine(&[CV_SE, CV_SR]) else { return };
    let clip = spike("clearvoice/fixtures/noisy_in.f32");
    if !clip.is_file() {
        eprintln!("skipped: no {}", clip.display());
        return;
    }
    let dir = temp("enhance-cold");
    let cache = dir.join("cache");
    e.set_onnx_cache(Some(cache.clone()));
    let input = wav(&dir, "two.wav", &read_f32(&clip)[..96_000], 48_000);
    let ids = [CV_SE.to_string(), CV_SR.to_string()];
    let job = |n: u64| {
        let out = dir.join(format!("out{n}.wav")).to_string_lossy().into_owned();
        let p = EnhanceParams {
            input: input.clone(),
            output: out,
            engine: Some("clearvoice".into()),
            denoise: Some(true),
            restore: Some(true),
            chunks: None,
            chunk: None,
        };
        e.unload(Some(&ids));
        let t = Instant::now();
        enhance(&e, &e.register(400 + n).unwrap(), &p).unwrap();
        t.elapsed().as_secs_f64()
    };
    let beside = |path: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(path.parent().unwrap()).unwrap().flatten().map(|f| f.path()).filter(|f| f.to_string_lossy().contains(".opt-")).collect()
    };
    let copies = || -> Vec<PathBuf> {
        [CV_SE, CV_SR]
            .iter()
            .map(|id| {
                let (spec, path) = e.require(id).unwrap();
                onnx::copy_for(&e, &cache, &path, &spec.sha256, e.device.ort.cuda, tuning(id)).unwrap()
            })
            .collect()
    };
    let before: Vec<Vec<PathBuf>> = [CV_SE, CV_SR].iter().map(|id| beside(&e.require(id).unwrap().1)).collect();
    // The first cold job writes the copies when they aren't there yet.
    let first = job(0);
    for copy in copies() {
        assert!(copy.is_file() && copy.starts_with(&cache), "no copy {}", copy.display());
    }
    for (id, was) in [CV_SE, CV_SR].iter().zip(&before) {
        assert_eq!(&beside(&e.require(id).unwrap().1), was, "{id}: a file was written next to the export");
    }
    // The sessions from the exports, as in earlier versions.
    e.unload(Some(&ids));
    let t = Instant::now();
    for id in [CV_SE, CV_SR] {
        let (_, path) = e.require(id).unwrap();
        drop(onnx::open_with(id, &path, e.device.ort.cuda, tuning(id)).unwrap());
    }
    let exports = t.elapsed().as_secs_f64();
    let cold = job(1);
    eprintln!("first cold job {first:.2} s; both sessions from the exports {exports:.2} s; a cold job from the copies {cold:.2} s");
    assert!(cold < 0.75 * exports, "a cold job {cold:.2} s, the exports' sessions alone {exports:.2} s");
    // A copy cut short (a full disk, a crash of the machine) is rebuilt.
    let se = copies().remove(0);
    let len = std::fs::metadata(&se).unwrap().len();
    std::fs::File::options().write(true).open(&se).unwrap().set_len(len / 2).unwrap();
    job(2);
    assert_eq!(std::fs::metadata(&se).unwrap().len(), len, "the cut-short copy was not rebuilt");
    e.set_onnx_cache(None);
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(&dir);
}

/// On the CPU, Enhance warns with an estimate first, then the time left.
#[test]
fn the_cpu_progress_line_estimates_then_counts_down() {
    assert_eq!(cpu_progress_line("clearvoice", 60.0, 0.0, Duration::ZERO), "Enhancing on the CPU (slow): up to about 8 min for this 1 min clip");
    assert_eq!(cpu_progress_line("sidon", 20.0, 0.0, Duration::ZERO), "Enhancing on the CPU (slow): up to about 30 s for this 20 s clip");
    assert_eq!(cpu_progress_line("clearvoice", 60.0, 0.25, Duration::from_secs(40)), "Enhancing on the CPU (slow): about 2 min left");
    assert_eq!(cpu_progress_line("clearvoice", 60.0, 0.5, Duration::from_secs(45)), "Enhancing on the CPU (slow): about 45 s left");
    assert!(cpu_progress_line("clearvoice", 60.0, 0.01, Duration::from_secs(5)).contains("up to about"), "too early to tell");
    assert_eq!(cpu_progress_line("sidon", 20.0, 1.0, Duration::from_secs(9)), "Enhancing on the CPU (slow): about 0 s left");
    assert_eq!(cpu_progress_line("clearvoice", 81.0, 0.0, Duration::ZERO), "Enhancing on the CPU (slow): up to about 10 min 48 s for this 1 min 21 s clip");
}
