use effectcraft_library::sfx::{self, PEAK, RATE, SOUNDS};

fn peak(v: &[f32]) -> f64 {
    v.iter().fold(0.0f64, |m, s| m.max(f64::from(s.abs())))
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn by(id: &str) -> Vec<f32> {
    sfx::render(sfx::find(id).expect("sound"))
}

#[test]
fn every_sound_has_the_listed_length_peak_and_quiet_ends() {
    assert_eq!(SOUNDS.len(), 8);
    for s in &SOUNDS {
        let v = sfx::render(s);
        assert_eq!(v.len(), (s.seconds * f64::from(RATE)).round() as usize, "{}", s.id);
        assert!(v.iter().all(|x| x.is_finite()), "{}", s.id);
        let p = peak(&v);
        assert!((p - PEAK).abs() < 0.002, "{}: peak {p}", s.id);
        assert!(rms(&v) > 0.02, "{} is nearly silent", s.id);
        assert!(v.first().is_some_and(|x| x.abs() < 0.01) && v.last().is_some_and(|x| x.abs() < 0.01), "{} clicks at an end", s.id);
    }
}

#[test]
fn a_sound_is_the_same_bytes_every_time() {
    for s in &SOUNDS {
        let (a, b) = (sfx::wav(s), sfx::wav(s));
        assert_eq!(a, b, "{}", s.id);
        assert_eq!(a.len(), 44 + 2 * (s.seconds * f64::from(RATE)).round() as usize);
        assert_eq!(a.get(..4), Some(&b"RIFF"[..]));
        assert_eq!(a.get(8..12), Some(&b"WAVE"[..]));
    }
}

#[test]
fn the_wavs_hash_to_their_pinned_values() {
    let got: Vec<(&str, u64)> = SOUNDS.iter().map(|s| (s.id, sfx::fnv1a(&sfx::wav(s)))).collect();
    let want: Vec<(&str, u64)> = vec![
        ("whoosh", 0xe52b710513995398),
        ("swoosh", 0x70913c81c2c501aa),
        ("pop", 0xb609c1732738f731),
        ("ding", 0x5e3b061d5c140e41),
        ("riser", 0xca788fc8f74b214b),
        ("record-scratch", 0x2f645adaf8cc2c68),
        ("click", 0x47c0756055e5902c),
        ("boom", 0x6770dcf47047c2ee),
    ];
    if std::env::var("PRINT_SFX_HASHES").is_ok() {
        for (id, h) in &got {
            println!("(\"{id}\", {h:#018x}),");
        }
    }
    assert_eq!(got, want);
}

#[test]
fn the_sounds_have_the_shape_their_names_promise() {
    let quarter = |v: &[f32], q: usize| rms(v.get(q * v.len() / 4..(q + 1) * v.len() / 4).unwrap_or(&[]));
    let r = by("riser");
    assert!(quarter(&r, 3) > 3.0 * quarter(&r, 0), "the riser doesn't build");
    for id in ["pop", "click", "ding", "boom"] {
        let v = by(id);
        assert!(quarter(&v, 0) > 4.0 * quarter(&v, 3), "{id} doesn't decay");
    }
    let w = by("whoosh");
    assert!(quarter(&w, 1) > 2.0 * quarter(&w, 3));
    // The boom is low: more energy below ~200 Hz than above (a one-pole split).
    let mut lp = 0.0f64;
    let (mut low, mut high) = (0.0f64, 0.0f64);
    for s in &by("boom") {
        lp += 0.026 * (f64::from(*s) - lp);
        low += lp * lp;
        high += (f64::from(*s) - lp).powi(2);
    }
    assert!(low > high, "the boom isn't low");
    assert!(sfx::find("nope").is_none());
}

#[test]
fn the_record_scratch_goes_quiet_between_strokes_and_ends_in_a_slowdown() {
    let v = by("record-scratch");
    let at = |t: f64| v.get((t * f64::from(RATE)) as usize..((t + 0.01) * f64::from(RATE)) as usize).map_or(0.0, rms);
    assert!(at(0.08) > 2.0 * at(0.158));
    assert!(at(0.25) > 2.0 * at(0.338));
    assert!(at(0.45) > 3.0 * at(0.75));
}

/// Writes the eight WAVs for listening to `$LIBRARY_SOUNDS_OUT` (run with `--ignored`).
#[test]
#[ignore = "writes files for listening"]
fn write_the_sounds_for_listening() {
    let dir = std::env::var("LIBRARY_SOUNDS_OUT").expect("LIBRARY_SOUNDS_OUT");
    std::fs::create_dir_all(&dir).expect("dir");
    for s in &SOUNDS {
        std::fs::write(std::path::Path::new(&dir).join(sfx::file_name(s)), sfx::wav(s)).expect("write");
    }
}

/// The ding and the boom were still ringing about 20 dB under their loudest
/// when the 6 ms end fade cut them off. Every sound but the riser (which stops on the beat by
/// design) now dies away: its last 20 ms are at least 35 dB under its loudest 20 ms.
#[test]
fn every_sound_but_the_riser_dies_away_before_its_end() {
    let win = (0.02 * f64::from(RATE)) as usize;
    for s in SOUNDS.iter().filter(|s| s.id != "riser") {
        let v = sfx::render(s);
        let loudest = v.chunks(win).map(rms).fold(0.0f64, f64::max);
        let end = rms(v.get(v.len() - win..).unwrap_or(&[]));
        let db = 20.0 * (end.max(1e-9) / loudest).log10();
        assert!(db < -35.0, "{} ends {db:.1} dB under its loudest", s.id);
    }
}
