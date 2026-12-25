//! Sidon's signal path against the Python bridge.
//!
//! The plain tests use the committed front-end fixtures (`testdata/sidon`, 0.6 s at 48 / 44.1 /
//! 16 kHz, made by `..\model-export\sidon\make_fixtures.py` from the bridge's own `run_sidon`) and
//! scipy's numbers. The `--ignored` ones need the ONNX exports and the chain fixtures (outside git,
//! `..\model-export\sidon\{onnx,fixtures}`; `EFFECTCRAFT_SIDON_DIR` overrides the folder) and
//! ONNX Runtime (CUDA when built with `--features cuda`):
//! `cargo test -p effectcraft-ml --profile gate --features cuda --lib audio::sidon -- --ignored --nocapture --test-threads 1`

use std::path::{Path, PathBuf};
use std::time::Instant;

use super::*;
use crate::vision::onnx::{self, OnnxModel};

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn read_i16(p: &Path) -> Vec<i16> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect()
}

fn read_rate(p: &Path) -> u32 {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).trim().parse().unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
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

fn padded(x16: &[f32]) -> Vec<f32> {
    let mut v = vec![0.0; PAD];
    v.extend_from_slice(x16);
    v.extend(std::iter::repeat_n(0.0, PAD));
    v
}

/// Plan item 3: the input stage (peak, high-pass, 16 kHz) and the w2v-BERT features ≤ 1e-4.
#[test]
fn front_end_matches_the_bridge() {
    let dir = crate::testutil::testdata("sidon");
    for i in 0..3 {
        let rate = read_rate(&dir.join(format!("fe{i}.rate")));
        let x: Vec<f32> = read_i16(&dir.join(format!("fe{i}.i16"))).iter().map(|v| f32::from(*v) / 32768.0).collect();
        let ours = prepare(&x, rate);
        let want = read_f32(&dir.join(format!("fe{i}_x16.f32")));
        let d = max_diff(&ours, &want);
        let feats = read_f32(&dir.join(format!("fe{i}_feats.f32")));
        let (frames, f) = features(&padded(&want));
        assert_eq!(frames * FEATS, feats.len());
        let df = max_diff(&f, &feats);
        let (_, f2) = features(&padded(&ours));
        let df2 = max_diff(&f2, &feats);
        eprintln!("fixture {i} ({rate} Hz): 16 kHz input max abs {d:.2e}; features {df:.2e} (from ours {df2:.2e})");
        assert!(d <= 1e-4 && df <= 1e-4 && df2 <= 1e-4, "fixture {i}: {d} {df} {df2}");
    }
}

#[test]
fn resample_poly_matches_scipy() {
    let x: Vec<f64> = (0..200).map(|n| (n as f64 * 0.37).sin() + 0.1 * n as f64 / 200.0).collect();
    // scipy 1.17.1 `resample_poly(x, up, down)`: (length, indices, values).
    let cases: [(usize, usize, usize, [usize; 6], [f64; 6]); 3] = [
        (
            1,
            3,
            67,
            [0, 1, 7, 33, 65, 66],
            [0.10821168647022923, 0.8817879581653325, 1.006782648193665, -0.8275112461778934, 0.1896646304580778, -0.680851988664981],
        ),
        (
            160,
            441,
            73,
            [0, 1, 7, 36, 71, 72],
            [0.09686269467561615, 0.8400719278031731, 0.7648187782057526, -0.7849950918834935, -0.09064918792752566, -0.6812554876999233],
        ),
        (
            2,
            3,
            134,
            [0, 1, 7, 67, 132, 133],
            [0.034932446050121316, 0.5220205647272115, -0.6721357598965083, -0.4414742106784634, -0.8424006534314716, -0.44927682557452403],
        ),
    ];
    for (up, down, len, at, want) in cases {
        let y = resample_poly(&x, up, down);
        assert_eq!(y.len(), len, "{up}/{down}");
        for (i, w) in at.iter().zip(want) {
            assert!((y[*i] - w).abs() < 1e-12, "{up}/{down} [{i}]: {} vs {w}", y[*i]);
        }
    }
    // Reduced ratios and the identity.
    assert_eq!(resample_poly(&x, 2, 6), resample_poly(&x, 1, 3));
    assert_eq!(resample_poly(&x, 5, 5), x);
    assert!(resample_poly(&[], 1, 3).is_empty());
}

#[test]
fn chunks_follow_the_bridge() {
    assert!(chunks(0).is_empty());
    assert_eq!(chunks(100), vec![(0, 100)]);
    assert_eq!(chunks(CHUNK), vec![(0, CHUNK)]);
    // A tail under 1 s rides with the chunk before it.
    assert_eq!(chunks(CHUNK + 15_999), vec![(0, CHUNK + 15_999)]);
    assert_eq!(chunks(CHUNK + 16_000), vec![(0, CHUNK), (CHUNK, CHUNK + 16_000)]);
    assert_eq!(chunks(2 * CHUNK + 5), vec![(0, CHUNK), (CHUNK, 2 * CHUNK + 5)]);
}

#[test]
fn features_of_short_and_odd_inputs() {
    assert_eq!(features(&[0.0; 399]).0, 0);
    // One frame: no normalisation, padded with a row of ones.
    let (rows, f) = features(&[0.1; 400]);
    assert_eq!((rows, f.len()), (1, FEATS));
    assert!(f[MELS..].iter().all(|v| *v == 1.0) && f.iter().all(|v| v.is_finite()));
    // Silence: every band floored, then normalised to 0.
    let (rows, f) = features(&[0.0; 400 + 3 * 160]);
    assert_eq!(rows, 2);
    assert!(f.iter().all(|v| v.abs() < 1e-6), "{f:?}");
}

/// Stand-ins: an encoder that writes its frame index into each row and a decoder that reports
/// the frames it saw as samples, `DECODER_TRIM` short like Sidon's.
struct Probe;

impl Networks for Probe {
    fn encode(&self, _feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok((0..frames * HIDDEN).map(|i| (i / HIDDEN) as f32).collect())
    }
    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        // Channel 0 holds each frame's index: frame f fills samples f·960 …
        Ok((0..frames * UPSAMPLE - DECODER_TRIM).map(|s| hidden[s / UPSAMPLE]).collect())
    }
}

#[test]
fn the_bridge_framing_carries_a_frame_keeps_the_bridges_length_and_stops_on_cancel() {
    // 100 s at 48 kHz: two chunks (96 s + 4 s).
    let n = 100 * 48_000;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin() * 0.3).collect();
    let mut seen = vec![];
    let y = enhance_framed(&x, 48_000, &Probe, Framing::Bridge, &mut |f| {
        seen.push(f);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![0.0, 0.5, 1.0]);
    // Chunk 1: 96 s + 320 pad → 4800 frames → 4800·960 − 26 − 960; chunk 2: 1 carried + 200.
    let first = 4800 * UPSAMPLE - DECODER_TRIM - UPSAMPLE;
    assert_eq!(y.len(), first + 201 * UPSAMPLE - DECODER_TRIM - UPSAMPLE);
    assert!(y.len() <= n);
    // The second chunk starts with the first chunk's last frame (index 4799), then its own 0.
    assert_eq!(y[first - 1], 4798.0);
    assert_eq!(&y[first..first + UPSAMPLE], &vec![4799.0; UPSAMPLE][..]);
    assert_eq!(y[first + UPSAMPLE], 0.0);
    // 44.1 kHz: the output never runs past ⌊48000 / 44100 · n⌋.
    let x: Vec<f32> = (0..44_100).map(|i| ((i as f32) * 0.01).sin() * 0.3).collect();
    let y = enhance_framed(&x, 44_100, &Probe, Framing::Bridge, &mut |_| Ok(())).unwrap();
    assert!(y.len() <= 48_000 && y.len() >= 48_000 - 2 * UPSAMPLE, "{}", y.len());
    let r = enhance(&x, 44_100, &Probe, &mut |_| Err(JobError::Cancelled));
    assert!(matches!(r, Err(JobError::Cancelled)));
    assert!(enhance(&x, 0, &Probe, &mut |_| Ok(())).is_err());
    assert!(enhance(&[0.0; 10], 48_000, &Probe, &mut |_| Ok(())).is_err());
}

/// A small card's 48 s chunks: the same bounds rule at the shorter length,
/// the result still exactly the input's length and in step at each join; 96 s is level 0.
#[test]
fn shorter_chunks_keep_the_length_and_the_joins() {
    assert_eq!((chunk_at(0), chunk_at(1), chunk_at(2), chunk_at(9)), (CHUNK, CHUNK / 2, CHUNK / 2, CHUNK / 2));
    assert_eq!(chunks_of(CHUNK, CHUNK), chunks(CHUNK));
    let half = chunk_at(1);
    assert_eq!(chunks_of(CHUNK + 5, half), vec![(0, half), (half, CHUNK + 5)], "a 5-sample tail rides along");
    assert_eq!(chunks_of(2 * half + 16_000, half), vec![(0, half), (half, 2 * half), (2 * half, 2 * half + 16_000)]);
    // 100 s at 48 kHz in 48 s chunks: three passes, the input's length, the delay off the front.
    let n = 100 * 48_000;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin() * 0.3).collect();
    let mut seen = vec![];
    let y = enhance_chunked(&x, 48_000, &Probe, Framing::Aligned, half, &mut |f| {
        seen.push(f);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen.len(), 4, "three chunks and the end: {seen:?}");
    assert_eq!(y.len(), n);
    // Chunk 1 (48 s + 320 pad: 2400 frames) keeps 2399 whole frames; the carried frame follows.
    let join = 2399 * UPSAMPLE - DELAY;
    assert_eq!((y[join - 1], y[join], y[join + UPSAMPLE - 1], y[join + UPSAMPLE]), (2398.0, 2399.0, 2399.0, 0.0));
    // 96 s chunks are what `enhance` always did.
    let full = enhance_chunked(&x, 48_000, &Probe, Framing::Aligned, CHUNK, &mut |_| Ok(())).unwrap();
    assert_eq!(full, enhance(&x, 48_000, &Probe, &mut |_| Ok(())).unwrap());
}

// ---- live: the exports in ONNX Runtime against the bridge ------------------------------------------------------

fn spike_dir() -> PathBuf {
    std::env::var_os("EFFECTCRAFT_SIDON_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/sidon"))
}

struct Ort {
    fe: OnnxModel,
    dec: OnnxModel,
    cuda: bool,
}

fn first(outs: Vec<(String, Vec<usize>, Vec<f32>)>, id: &str) -> Result<Vec<f32>, JobError> {
    outs.into_iter().next().map(|o| o.2).ok_or_else(|| JobError::internal(format!("{id}: no output")))
}

impl Networks for Ort {
    fn encode(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.fe.run_outputs(&[("feats", feats, vec![1, frames, FEATS])], &[])?, &self.fe.id)
    }
    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.dec.run_outputs(&[("hidden", hidden, vec![1, HIDDEN, frames])], &[])?, &self.dec.id)
    }
}

/// The exports in ONNX Runtime (CUDA when the build and the machine have it), or None (skipped).
fn live() -> Option<Ort> {
    let e = crate::vision::tests::ort_engine()?;
    let cuda = e.device.vram().is_some();
    let dir = spike_dir().join("onnx");
    let (fe, dec) = (dir.join("sidon_fe.onnx"), dir.join("sidon_dec.onnx"));
    if !fe.is_file() || !dec.is_file() || !spike_dir().join("fixtures").is_dir() {
        eprintln!("skipped: no exports / fixtures in {}", spike_dir().display());
        return None;
    }
    eprintln!("ONNX Runtime on {}", if cuda { "CUDA" } else { "the CPU" });
    // The arena gives back what each run grew it by (the frame models' choice): without it a 96 s
    // chunk after shorter ones runs out of memory (its 1.5 GB attention buffers fit no freed chunk).
    let open = |id, p: &Path| onnx::open_with(id, p, cuda, onnx::FRAME_ARENA).unwrap();
    Some(Ort { fe: open("sidon-fe", &fe), dec: open("sidon-dec", &dec), cuda })
}

fn fixture(name: &str) -> Vec<f32> {
    read_f32(&spike_dir().join("fixtures").join(name))
}

fn transpose(h: &[f32], frames: usize) -> Vec<f32> {
    let mut t = vec![0.0; h.len()];
    for (f, row) in h.as_chunks::<HIDDEN>().0.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            t[c * frames + f] = *v;
        }
    }
    t
}

/// Each network on the bridge's own tensors (the noisy clip's one chunk).
#[test]
#[ignore = "needs the Sidon exports, their fixtures and ONNX Runtime"]
fn live_networks_match_the_bridge() {
    let Some(nets) = live() else { return };
    let x16 = prepare(&fixture("noisy_in.f32"), 48_000);
    let (frames, feats) = features(&padded(&x16));
    let want = fixture("win_feats.f32");
    let df = max_diff(&feats, &want);
    eprintln!("features (10 s): max abs {df:.2e}");
    let h = nets.encode(&want, frames).unwrap();
    let want_h = fixture("win_hidden.f32");
    let dh = max_diff(&h, &want_h);
    let peak = want_h.iter().fold(0f32, |m, v| m.max(v.abs()));
    eprintln!("encoder (ORT vs torch, same features): max abs {dh:.2e} (peak {peak:.1})");
    let y = nets.decode(&transpose(&want_h, frames), frames).unwrap();
    let want_y = fixture("win_wav.f32");
    assert_eq!(y.len(), want_y.len());
    assert_eq!(y.len(), frames * UPSAMPLE - DECODER_TRIM);
    let db = si_sdr(&y, &want_y);
    eprintln!("decoder (ORT vs torch, same hidden): SI-SDR {db:.1} dB");
    assert!(df <= 1e-3 && dh <= 1e-2 * peak && db >= 40.0);
}

/// On CUDA, ONNX Runtime 1.28 left the last row of the encoder's relative-position
/// term wrong (garbage that changes run to run: up to 0.25 on real features, 1 % on the other rows)
/// once the term's `L × L` int64 index tensor passes 2^24 elements, at 1 length in 8 above 4096 rows
/// (82 s chunks: 4097, 4105, … 4801, `L % 8 == 1`; ORT on the CPU and torch are right). The export
/// now builds those indices in four row blocks (`export_sidon.py` `Shim.einsum`). The encoder on
/// CUDA against the same export on the CPU (≤ 1.3e-5 from the TorchScript) at those lengths.
#[test]
#[ignore = "needs the Sidon exports, their fixtures and ONNX Runtime with CUDA"]
fn live_long_chunks_match_on_cuda_and_the_cpu() {
    let Some(nets) = live() else { return };
    if !nets.cuda {
        eprintln!("skipped: needs a CUDA build and GPU");
        return;
    }
    let cpu = onnx::open_with("sidon-fe-cpu", &spike_dir().join("onnx").join("sidon_fe.onnx"), false, onnx::FRAME_ARENA).unwrap();
    let x16 = prepare(&fixture("long_in.f32"), 44_100);
    let mut worst = 0f32;
    for rows in [4097, 4105, 4801, 4850] {
        // Samples whose padded features have 2 · rows frames.
        let n = (2 * rows - 1) * SHIFT + 80;
        let (r, feats) = features(&padded(&x16[..n]));
        assert_eq!(r, rows);
        let gpu = nets.encode(&feats, rows).unwrap();
        let want = first(cpu.run_outputs(&[("feats", &feats, vec![1, rows, FEATS])], &[]).unwrap(), "cpu").unwrap();
        let d = max_diff(&gpu, &want);
        let last = max_diff(&gpu[(rows - 1) * HIDDEN..], &want[(rows - 1) * HIDDEN..]);
        eprintln!("{rows} rows: CUDA vs CPU max abs {d:.2e} (last row {last:.2e})");
        worst = worst.max(d);
    }
    assert!(worst <= 1e-3, "worst {worst:.2e}");
}

/// Plan item 3: the whole chain against the bridge on the three 2710 clips and a 100 s 44.1 kHz
/// one (two chunks), SI-SDR ≥ 40 dB. Also how far the bridge is from itself and from its own
/// TF32-off run.
#[test]
#[ignore = "needs the Sidon exports, their fixtures and ONNX Runtime"]
fn live_chains_match_the_bridge() {
    let Some(nets) = live() else { return };
    let mut worst = f64::INFINITY;
    for name in ["noisy", "band", "clean", "long"] {
        let x = fixture(&format!("{name}_in.f32"));
        let rate = read_rate(&spike_dir().join("fixtures").join(format!("{name}_in.rate")));
        let t = Instant::now();
        let y = enhance_framed(&x, rate, &nets, Framing::Bridge, &mut |_| Ok(())).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let bridge = fixture(&format!("{name}_sidon.f32"));
        let f32_run = fixture(&format!("{name}_sidon_f32.f32"));
        let again = fixture(&format!("{name}_sidon_again.f32"));
        let db = si_sdr(&y, &bridge);
        eprintln!(
            "{name:>5}: SI-SDR {db:.1} dB vs the bridge, {:.1} vs its TF32-off run; bridge vs itself {:.1}, vs TF32 off {:.1} ({secs:.2} s)",
            si_sdr(&y, &f32_run),
            si_sdr(&again, &bridge),
            si_sdr(&f32_run, &bridge)
        );
        worst = worst.min(db);
    }
    assert!(worst >= 40.0, "worst {worst:.1} dB");
}

/// The one-minute clip and the 100 s 44.1 kHz fixture (two chunks, one of 96 s),
/// the models loaded once: the first run and the median of three more, in seconds per minute.
#[test]
#[ignore = "needs the Sidon exports, their fixtures and ONNX Runtime"]
fn live_one_minute_time() {
    let t0 = Instant::now();
    let Some(nets) = live() else { return };
    eprintln!("load both: {:.2} s", t0.elapsed().as_secs_f64());
    let minute = spike_dir().join("../clearvoice/fixtures/minute_in.f32");
    if !minute.is_file() {
        eprintln!("skipped: no {}", minute.display());
        return;
    }
    let clips = [("minute", read_f32(&minute), 48_000), ("long", fixture("long_in.f32"), 44_100)];
    for (name, x, rate) in &clips {
        let secs = x.len() as f64 / f64::from(*rate);
        let mut runs = vec![];
        for _ in 0..4 {
            let t = Instant::now();
            let _ = enhance(x, *rate, &nets, &mut |_| Ok(())).unwrap();
            runs.push(t.elapsed().as_secs_f64());
        }
        let mut warm = runs[1..].to_vec();
        warm.sort_by(f64::total_cmp);
        eprintln!(
            "{name:>6}: first {:.2} s, warm median {:.2} s ({:.2}-{:.2}) -> {:.2} s per minute",
            runs[0],
            warm[1],
            warm[0],
            warm[2],
            warm[1] * 60.0 / secs
        );
        let t = Instant::now();
        let x16 = prepare(x, *rate);
        for (a, b) in chunks(x16.len()) {
            let _ = features(&padded(&x16[a..b]));
        }
        eprintln!("{name:>6}: front end alone {:.2} s per minute", t.elapsed().as_secs_f64() * 60.0 / secs);
    }
}

/// stand-ins whose outputs depend on what they're given: the encoder's rows on the
/// chunk's features and the frame index, the decoder's samples on a frame and its successor (so
/// the carried frame shapes the next chunk's first samples, as Sidon's convolutions do).
struct Mix;

impl Networks for Mix {
    fn encode(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok((0..frames * HIDDEN)
            .map(|i| {
                let f = i / HIDDEN;
                let row = &feats[f * FEATS..(f + 1) * FEATS];
                f as f32 * 1e-3 + row.iter().sum::<f32>() / FEATS as f32 + (i % HIDDEN) as f32 * 1e-6
            })
            .collect())
    }
    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok((0..frames * UPSAMPLE - DECODER_TRIM)
            .map(|s| {
                let f = s / UPSAMPLE;
                hidden[f] + 0.25 * hidden[(f + 1).min(frames - 1)] + (s % UPSAMPLE) as f32 * 1e-5
            })
            .collect())
    }
}

/// today's chunk loop as it was before the parts (frozen: the parts must give it
/// bit for bit).
fn enhance_chunked_plain(x: &[f32], rate: u32, nets: &dyn Networks, chunk: usize) -> Vec<f32> {
    let n_out = (f64::from(OUT_RATE) / f64::from(rate) * x.len() as f64) as usize;
    let x16 = prepare(x, rate);
    let bounds = chunks_of(x16.len(), chunk);
    let mut out: Vec<f32> = Vec::new();
    let mut carry: Option<Vec<f32>> = None;
    for (i, (a, b)) in bounds.iter().enumerate() {
        let last = i + 1 == bounds.len();
        let mut c = vec![0.0f32; PAD];
        c.extend_from_slice(&x16[*a..*b]);
        c.extend(std::iter::repeat_n(0.0, PAD));
        let (frames, feats) = features(&c);
        let h = nets.encode(&feats, frames).unwrap();
        let mut hidden = carry.take().unwrap_or_default();
        hidden.extend_from_slice(&h);
        let t = hidden.len() / HIDDEN;
        carry = Some(hidden[(t - 1) * HIDDEN..].to_vec());
        let mut tr = vec![0.0f32; hidden.len()];
        for (f, row) in hidden.as_chunks::<HIDDEN>().0.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                tr[c * t + f] = *v;
            }
        }
        let y = nets.decode(&tr, t).unwrap();
        let cut = if last { 0 } else { UPSAMPLE - DECODER_TRIM };
        out.extend_from_slice(&y[..y.len() - cut]);
    }
    out.drain(..DELAY.min(out.len()));
    out.resize(n_out, 0.0);
    out
}

/// A Sidon run split into parts (two cards' shares) and joined gives the whole run
/// bit for bit: 2 and 3 parts, a short last chunk, both chunk levels, 48 and 44.1 kHz; the whole run
/// equals today's loop; a part out of range is refused.
#[test]
fn parts_joined_are_the_whole_run_bit_for_bit() {
    let quiet = &mut |_: f64| Ok(());
    for (rate, secs, chunk) in [(48_000u32, 7.5f64, 16_000 * 2), (44_100, 5.3, 16_000 * 2), (48_000, 9.2, 16_000 * 3), (16_000, 6.0, 16_000)] {
        let n = (secs * f64::from(rate)) as usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0021).sin() * 0.3 + ((i as f32) * 0.37).cos() * 0.05).collect();
        let frozen = enhance_chunked_plain(&x, rate, &Mix, chunk);
        let whole = enhance_chunked(&x, rate, &Mix, Framing::Aligned, chunk, quiet).unwrap();
        assert!(whole.iter().map(|v| v.to_bits()).eq(frozen.iter().map(|v| v.to_bits())), "{rate} {secs}: the whole run moved");
        let all = enhance_part(&x, rate, &Mix, Framing::Aligned, chunk, None, quiet).unwrap();
        let k = all.chunks;
        assert!(k >= 3, "{k} chunks");
        for cuts in [vec![1], vec![k - 1], vec![1, 2]] {
            let mut edges = vec![0];
            edges.extend(&cuts);
            edges.push(k);
            let mut joined = Vec::new();
            for w in edges.windows(2) {
                let p = enhance_part(&x, rate, &Mix, Framing::Aligned, chunk, Some(w[0]..w[1]), quiet).unwrap();
                assert_eq!((p.chunks, p.n_out), (k, all.n_out));
                joined.extend(p.samples);
            }
            joined.resize(all.n_out, 0.0);
            assert!(joined.iter().map(|v| v.to_bits()).eq(whole.iter().map(|v| v.to_bits())), "{rate} {secs} cut at {cuts:?}");
        }
    }
    let x = vec![0.1f32; 48_000 * 4];
    assert!(enhance_part(&x, 48_000, &Mix, Framing::Aligned, 16_000, Some(5..9), quiet).is_err(), "past the end");
    assert_eq!(enhance_part(&x, 48_000, &Mix, Framing::Aligned, 16_000, Some(2..u32::MAX as usize), quiet).unwrap().chunks, 4, "to the end");
    assert!(enhance_part(&x, 48_000, &Mix, Framing::Aligned, 16_000, Some(1..1), quiet).is_err());
    assert!(enhance_part(&x, 48_000, &Mix, Framing::Bridge, 16_000, Some(0..1), quiet).is_err(), "the bridge's framing runs whole");
}
