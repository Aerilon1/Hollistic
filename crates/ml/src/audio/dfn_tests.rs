//! DeepFilterNet3's front end against the reference.

use super::*;

/// The reference's band layout at 48 kHz / 960 / 32 bands / at least 2 bins (`erb_widths()`).
const REFERENCE_WIDTHS: [usize; 32] = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67];

#[test]
fn erb_bands_and_alpha_match_the_reference() {
    let w = erb_widths();
    assert_eq!(w, REFERENCE_WIDTHS);
    assert_eq!(w.iter().sum::<usize>(), BINS);
    assert_eq!(norm_alpha(), 0.99);
    // The Vorbis window overlaps-adds to one (power complementary).
    let win = window();
    for i in 0..HOP {
        assert!((win[i] * win[i] + win[i + HOP] * win[i + HOP] - 1.0).abs() < 1e-6, "{i}");
    }
}

fn signal(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.013).sin() * 0.4 + ((i * 7919 % 101) as f32 / 101.0 - 0.5) * 0.1).collect()
}

#[test]
fn analysis_then_synthesis_is_the_input_one_hop_late() {
    let x = signal(HOP * 40);
    let y = synthesis(&analysis(&x));
    assert_eq!(y.len(), x.len());
    let err = (HOP..x.len()).map(|i| (y[i] - x[i - HOP]).abs()).fold(0f32, f32::max);
    assert!(err < 1e-5, "{err}");
}

/// Gains of one and a deep filter that passes the current frame through.
struct Identity;
impl Nets for Identity {
    fn run(&self, f: &Features) -> Result<Gains, JobError> {
        let mut coefs = vec![0f32; f.frames * NB_DF * DF_ORDER * 2];
        for t in 0..f.frames {
            for k in 0..NB_DF {
                coefs[((t * NB_DF + k) * DF_ORDER + (DF_ORDER - 1 - DF_LOOKAHEAD)) * 2] = 1.0;
            }
        }
        Ok(Gains { erb: vec![1.0; f.frames * NB_ERB], coefs })
    }
}

/// Everything removed.
struct Silence;
impl Nets for Silence {
    fn run(&self, f: &Features) -> Result<Gains, JobError> {
        Ok(Gains { erb: vec![0.0; f.frames * NB_ERB], coefs: vec![0.0; f.frames * NB_DF * DF_ORDER * 2] })
    }
}

#[test]
fn identity_networks_give_the_input_back_in_time() {
    let x = signal(48_000 + 123);
    let y = enhance(&x, &Identity, None, &mut |_| Ok(())).unwrap();
    assert_eq!(y.len(), x.len());
    let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err < 1e-5, "{err}");
    // Removing everything with a 12 dB limit keeps the input 12 dB down.
    let y = enhance(&x, &Silence, Some(12.0), &mut |_| Ok(())).unwrap();
    let lim = 10f32.powf(-12.0 / 20.0);
    let err = x.iter().zip(&y).map(|(a, b)| (a * lim - b).abs()).fold(0f32, f32::max);
    assert!(err < 1e-5, "{err}");
    assert!(enhance(&[], &Silence, None, &mut |_| Ok(())).unwrap().is_empty());
}

#[test]
fn the_networks_read_two_frames_ahead() {
    let x = signal(HOP * 10);
    let f = features(&analysis(&x));
    let a = f.ahead();
    assert_eq!(a.erb[..NB_ERB], f.erb[2 * NB_ERB..3 * NB_ERB]);
    assert!(a.erb[(f.frames - 2) * NB_ERB..].iter().all(|v| *v == 0.0));
    // The imaginary plane shifts on its own.
    let im = f.frames * NB_DF;
    assert_eq!(a.cplx[im..im + NB_DF], f.cplx[im + 2 * NB_DF..im + 3 * NB_DF]);
    // A gain answer of the wrong size is an error, not a short output.
    struct Short;
    impl Nets for Short {
        fn run(&self, _: &Features) -> Result<Gains, JobError> {
            Ok(Gains { erb: vec![1.0; 3], coefs: vec![] })
        }
    }
    let Err(JobError::Failed(_, why)) = enhance(&x, &Short, None, &mut |_| Ok(())) else { panic!("a short answer passed") };
    assert!(why.contains("gains"), "{why}");
}

/// The reference dump (`..\model-export\dfn3-fixture`, outside git; made once from the reference
/// library: `input.f32`, `window.f32`, `spec.f32` (T × 481 × re/im), `erb_feat.f32`, `unit_feat.f32`
/// (T × 96 × re/im), `synthesis.f32`). Skipped when it isn't there.
fn fixture() -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("EFFECTCRAFT_DFN3_FIXTURE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/dfn3-fixture"));
    dir.join("input.f32").is_file().then_some(dir)
}

fn read_f32(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn features_match_the_reference_dump() {
    let Some(dir) = fixture() else {
        eprintln!("no DFN3 fixture: skipped");
        return;
    };
    let x = read_f32(&dir.join("input.f32"));
    assert!(max_diff(&window(), &read_f32(&dir.join("window.f32"))) < 1e-6);
    let spec = analysis(&x);
    let flat: Vec<f32> = spec.iter().flat_map(|c| [c.re, c.im]).collect();
    let r_spec = read_f32(&dir.join("spec.f32"));
    assert!(max_diff(&flat, &r_spec) < 1e-4, "spectrum {}", max_diff(&flat, &r_spec));
    let f = features(&spec);
    let erb = read_f32(&dir.join("erb_feat.f32"));
    assert!(max_diff(&f.erb, &erb) < 1e-4, "erb {}", max_diff(&f.erb, &erb));
    let unit = read_f32(&dir.join("unit_feat.f32"));
    let n = f.frames * NB_DF;
    let ours: Vec<f32> = (0..n).flat_map(|i| [f.cplx[i], f.cplx[n + i]]).collect();
    assert!(max_diff(&ours, &unit) < 1e-4, "unit {}", max_diff(&ours, &unit));
    let syn = synthesis(&spec);
    let r_syn = read_f32(&dir.join("synthesis.f32"));
    assert!(max_diff(&syn, &r_syn) < 1e-4, "synthesis {}", max_diff(&syn, &r_syn));
}

/// The installed `config.ini` (registry row `dfn3-config`) describes the model
/// `dfn.rs`'s built-in constants were written for. Skips without the file.
#[test]
fn dfn3_config_matches_the_constants() {
    let Some(path) = crate::testutil::model_file("dfn3-config") else { return };
    let text = std::fs::read_to_string(&path).unwrap();
    let mut section = String::new();
    let mut values = std::collections::HashMap::new();
    for line in text.lines().map(str::trim) {
        if let Some(s) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            section = s.to_string();
        } else if let Some((k, v)) = line.split_once('=') {
            values.insert(format!("{section}.{}", k.trim()), v.trim().to_string());
        }
    }
    let get = |k: &str| -> usize { values.get(k).unwrap_or_else(|| panic!("{k} missing from {}", path.display())).parse().unwrap() };
    assert_eq!(get("df.sr"), SR as usize);
    assert_eq!(get("df.fft_size"), FFT);
    assert_eq!(get("df.hop_size"), HOP);
    assert_eq!(get("df.nb_erb"), NB_ERB);
    assert_eq!(get("df.nb_df"), NB_DF);
    assert_eq!(get("df.df_order"), DF_ORDER);
    assert_eq!(get("df.df_lookahead"), DF_LOOKAHEAD);
    assert_eq!(get("df.min_nb_erb_freqs"), MIN_NB_ERB_FREQS);
    assert_eq!(get("df.norm_tau") as f32, NORM_TAU);
    assert_eq!(get("deepfilternet.conv_lookahead"), CONV_LOOKAHEAD);
}
