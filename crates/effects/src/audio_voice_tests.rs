//! Voice Isolation with a mock separator.

use super::*;
use crate::audio_rack::cached;

/// A job whose separator halves the input (the "voice").
struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
    fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
        assert_eq!((req.model, req.mode), ("dfn3", "fast"));
        Ok(req.audio.iter().map(|v| v * 0.5).collect())
    }
}

fn steps(values: &[(&str, Value)]) -> Vec<Step> {
    let mut p = Params::default();
    for s in VOICE_ISOLATION.spec().params {
        p.values.insert(s.id.into(), s.default);
    }
    for (k, v) in values {
        p.values.insert((*k).into(), v.clone());
    }
    vec![Step { at: 0, params: p }]
}

fn dry() -> Vec<f32> {
    (0..4_800).map(|i| (i as f32 * 0.031).sin() * 0.5 + ((i * 31 % 17) as f32 / 17.0 - 0.5) * 0.2).collect()
}

/// Stem `s` (0 the voice, 1 the dereverbed voice) of a rendered entry.
fn stem(entry: &[f32], s: usize) -> Vec<f32> {
    entry.chunks(4).flat_map(|f| f.iter().skip(2 * s).take(2).copied()).collect()
}

fn mixed(wet: &[f32], values: &[(&str, Value)]) -> Vec<f32> {
    let d = dry();
    let mut out = vec![0.0; d.len()];
    VOICE_ISOLATION.mix(&d, wet, &steps(values), &mut out);
    out
}

#[test]
fn amount_zero_is_dry() {
    let wet = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[])).unwrap();
    for output in 0..2 {
        let out = mixed(&wet, &[("amount", num(0.0)), ("output", Value::Enum(output))]);
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), dry().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{output}");
    }
}

#[test]
fn voice_plus_background_is_dry() {
    let wet = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[])).unwrap();
    let voice = mixed(&wet, &[]);
    let background = mixed(&wet, &[("output", Value::Enum(1))]);
    let err = dry().iter().zip(voice.iter().zip(&background)).map(|(d, (v, b))| (v + b - d).abs()).fold(0f32, f32::max);
    assert!(err <= 1e-6, "{err}");
    // Both at 0 dB each is the dry input too; −inf-ish background is the voice.
    let both = mixed(&wet, &[("output", Value::Enum(2))]);
    assert!(dry().iter().zip(&both).all(|(d, b)| (d - b).abs() <= 1e-6));
    let voice_only = mixed(&wet, &[("output", Value::Enum(2)), ("backgroundGain", num(-120.0))]);
    assert!(voice.iter().zip(&voice_only).all(|(a, b)| (a - b).abs() <= 1e-6));
}

#[test]
fn live_params_keep_the_cache_key_and_the_high_pass_moves_it() {
    let keys = VOICE_ISOLATION.key_params();
    for live in ["amount", "output", "voiceGain", "backgroundGain", "dereverb"] {
        assert!(!keys.contains(&live), "{live}");
    }
    for keyed in ["mode", "voiceHighPass", "deess"] {
        assert!(keys.contains(&keyed), "{keyed}");
    }
    assert_eq!(VOICE_ISOLATION.model(&steps(&[])[0].params).as_deref(), Some("dfn3"));
    // Every parameter of the spec is either keyed or live in `mix` (none is forgotten).
    let ids: Vec<&str> = VOICE_ISOLATION.spec().params.iter().map(|s| s.id).collect();
    assert_eq!(ids, ["mode", "amount", "output", "voiceGain", "backgroundGain", "voiceHighPass", "deess", "dereverb", "restore"]);
    // The high-pass changes the rendered voice; off, the voice is the separator's exactly.
    let a = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[])).unwrap();
    let off = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[("voiceHighPass", num(0.0))])).unwrap();
    assert_ne!(stem(&a, 0), stem(&off, 0));
    assert_eq!(stem(&off, 0), dry().iter().map(|v| v * 0.5).collect::<Vec<_>>());
}

#[test]
fn the_popups_are_append_only() {
    assert_eq!(MODES[0], "Fast");
    assert_eq!(OUTPUTS, ["Voice", "Background", "Both"]);
    assert_eq!(MODE_MODELS.len(), MODES.len());
    assert!(cached::is_cached(ID) && crate::audio_rack::layers_only(ID));
    assert!(crate::find(ID).is_some(), "registered");
}

#[test]
fn without_a_separator_the_render_fails_with_a_reason() {
    struct Plain;
    impl AudioJob for Plain {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
    }
    cached::set_separator(None);
    let e = VOICE_ISOLATION.render(&Plain, &dry(), 48_000, &steps(&[])).unwrap_err();
    assert!(e.contains("AI worker"), "{e}");
    // A separator answering the wrong length is an error, not a short chunk.
    struct Short;
    impl AudioJob for Short {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, _: &SeparateReq) -> Result<Vec<f32>, String> {
            Ok(vec![0.0; 2])
        }
    }
    assert!(VOICE_ISOLATION.render(&Short, &dry(), 48_000, &steps(&[])).unwrap_err().contains("returned"));
}

/// Speech Studio's "Isolate voice first" and the effect make the same voice from the
/// same separator output: the render is `post` of it, byte for byte.
#[test]
fn the_render_is_post_of_the_separated_voice() {
    for (hp, deess) in [(HIGH_PASS_HZ, false), (120.0, true), (0.0, false)] {
        let st = steps(&[("voiceHighPass", num(hp)), ("deess", Value::Bool(deess))]);
        let rendered = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &st).unwrap();
        let mut voice: Vec<f32> = dry().iter().map(|v| v * 0.5).collect();
        post(&mut voice, 2, 48_000, &post_of(&st[0].params));
        assert_eq!(stem(&rendered, 0).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), voice.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{hp} {deess}");
    }
}

/// Best is appended (Fast stays index 0), asks for the separation network in
/// `best` mode and keys the cache by both of its models; a missing model's install hint reaches
/// the failed chunk as it is.
#[test]
fn best_is_appended_and_moves_the_cache_key() {
    assert_eq!(MODES[..2], ["Fast", "Best"]); // Music appended after
    assert_eq!(MODE_MODELS[..2], ["dfn3", "htdemucs"]);
    assert_eq!(MODE_KEYS.len(), MODES.len());
    let fast = steps(&[]);
    let best = steps(&[("mode", Value::Enum(1))]);
    assert_eq!(VOICE_ISOLATION.model(&fast[0].params).as_deref(), Some("dfn3"));
    assert_eq!(VOICE_ISOLATION.model(&best[0].params).as_deref(), Some("htdemucs-vocals+clearvoice"));
    assert!(VOICE_ISOLATION.key_params().contains(&"mode"));
    struct BestJob(std::cell::Cell<bool>);
    impl AudioJob for BestJob {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            assert_eq!((req.model, req.mode), ("htdemucs", "best"));
            self.0.set(true);
            Ok(req.audio.to_vec())
        }
    }
    let job = BestJob(false.into());
    let off = steps(&[("mode", Value::Enum(1)), ("voiceHighPass", num(0.0))]);
    assert_eq!(stem(&VOICE_ISOLATION.render(&job, &dry(), 48_000, &off).unwrap(), 0), dry());
    assert!(job.0.get());
    struct Missing;
    impl AudioJob for Missing {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, _: &SeparateReq) -> Result<Vec<f32>, String> {
            Err("Voice Isolation Best needs its separation model: install the model file at D:/m/audio/htdemucs/htdemucs_vocals.onnx".into())
        }
    }
    let e = VOICE_ISOLATION.render(&Missing, &dry(), 48_000, &best).unwrap_err();
    assert!(e.contains("install the model file at D:/m/audio/htdemucs/htdemucs_vocals.onnx"), "{e}");
}

/// The cache chunks meet without the cold start's difference: 5 s of
/// context each side and a 250 ms crossfade (the measured seam is `ml`'s
/// `live_chunk_seams_match_one_pass`); the entries of the old 1 s cropped seam stop matching.
#[test]
fn chunks_have_five_seconds_of_context_and_crossfade() {
    let p = crate::Params::default();
    assert_eq!(VOICE_ISOLATION.context(&p, 48_000), 5.0);
    assert_eq!(VOICE_ISOLATION.seam(), cached::Seam::Crossfade(250));
    assert_eq!(VOICE_ISOLATION.version(), 3);
}

/// The Fast hint shows while Mode is Fast only, above the Restore warning.
/// Best and Music show their own hints there.
#[test]
fn the_fast_hint_shows_for_fast_only() {
    assert_eq!(notes(0, 0), [FAST_HINT]);
    assert_eq!(notes(1, 0), [BEST_HINT]);
    assert_eq!(notes(0, 1), [FAST_HINT, RESTORE_HELP]);
    assert_eq!(notes(1, 1), [BEST_HINT, RESTORE_HELP]);
    assert!(FAST_HINT.contains("Best") && FAST_HINT.contains("music"));
}

/// Music is appended (index 2): the separation network alone
/// (`separate {model: "htdemucs", mode: "music"}`, no DeepFilterNet3 pass), keyed by that one model
/// so it never shares Best's cached voice; a saved Fast or Best instance keeps its request and key.
#[test]
fn music_is_appended_and_asks_for_the_network_alone() {
    assert_eq!(MODES, ["Fast", "Best", "Music"]);
    assert_eq!((MODE_MODELS.len(), MODE_KEYS.len()), (3, 3));
    struct Asked(std::cell::RefCell<Vec<(String, String)>>);
    impl AudioJob for Asked {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            self.0.borrow_mut().push((req.model.to_string(), req.mode.to_string()));
            Ok(req.audio.to_vec())
        }
    }
    let job = Asked(Default::default());
    // Modes 0 / 1 are what projects saved before Music store: they keep their request and key.
    let mut keys = vec![];
    for mode in 0..3 {
        let st = steps(&[("mode", Value::Enum(mode)), ("voiceHighPass", num(0.0))]);
        let wet = VOICE_ISOLATION.render(&job, &dry(), 48_000, &st).unwrap();
        assert_eq!(stem(&wet, 0), dry(), "{mode}: the separator's voice as it came");
        keys.push(VOICE_ISOLATION.model(&st[0].params).unwrap());
    }
    let asked = job.0.borrow();
    let asked: Vec<(&str, &str)> = asked.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    assert_eq!(asked, [("dfn3", "fast"), ("htdemucs", "best"), ("htdemucs", "music")]);
    assert_eq!(keys, ["dfn3", "htdemucs-vocals+clearvoice", "htdemucs-vocals"]);
    // Restore on Music names its restorer after the one model (still apart from Best + Restore).
    let restored = steps(&[("mode", Value::Enum(2)), ("restore", Value::Enum(1))]);
    assert_eq!(VOICE_ISOLATION.model(&restored[0].params).as_deref(), Some("htdemucs-vocals+sidon"));
    // Music shows its own hint.
    assert_eq!(notes(2, 0), [MUSIC_HINT]);
    // Output Background on Music is the input minus the network's voice (the instrumental).
    struct Half;
    impl AudioJob for Half {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            Ok(req.audio.iter().map(|v| v * 0.5).collect())
        }
    }
    let st = [("mode", Value::Enum(2)), ("voiceHighPass", num(0.0))];
    let wet = VOICE_ISOLATION.render(&Half, &dry(), 48_000, &steps(&st)).unwrap();
    let background = mixed(&wet, &[st[0].clone(), st[1].clone(), ("output", Value::Enum(1))]);
    assert!(dry().iter().zip(&background).all(|(d, b)| (d * 0.5 - b).abs() <= 1e-6));
}

/// Best is HTDemucs then ClearVoice: a Best instance saved before the switch
/// (popup index 1, the request it always sent) opens as Best, still asks for `htdemucs` / `best`
/// and is keyed by both new models, so its old DFN3 voice is never read; Restore names Sidon after
/// them; a missing ClearVoice export's hint reaches the failed chunk as the worker says it. The
/// mode hints say what each mode is for.
#[test]
fn a_saved_best_instance_opens_as_best_with_clearvoice() {
    let saved: Value = serde_json::from_str(&serde_json::to_string(&Value::Enum(1)).unwrap()).unwrap();
    let best = steps(&[("mode", saved)]);
    assert_eq!(MODES[best[0].params.e("mode") as usize], "Best");
    assert_eq!(VOICE_ISOLATION.model(&best[0].params).as_deref(), Some("htdemucs-vocals+clearvoice"));
    assert!(MODE_KEYS.iter().all(|k| !k.contains("+dfn3")), "no key pairs the network with DFN3");
    let restored = steps(&[("mode", Value::Enum(1)), ("restore", Value::Enum(1))]);
    assert_eq!(VOICE_ISOLATION.model(&restored[0].params).as_deref(), Some("htdemucs-vocals+clearvoice+sidon"));
    struct Asked(std::cell::RefCell<Vec<(String, String)>>);
    impl AudioJob for Asked {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            self.0.borrow_mut().push((req.model.to_string(), req.mode.to_string()));
            Err("Voice Isolation Best needs ClearVoice's denoise model: install the model file at D:/m/audio/clearvoice/mossformer2_se_48k.onnx".into())
        }
    }
    let job = Asked(Default::default());
    let e = VOICE_ISOLATION.render(&job, &dry(), 48_000, &best).unwrap_err();
    assert!(e.contains("install the model file at D:/m/audio/clearvoice/mossformer2_se_48k.onnx"), "{e}");
    assert_eq!(job.0.borrow().as_slice(), [("htdemucs".to_string(), "best".to_string())]);
    // Item 4: the Mode popup's hints.
    assert!(FAST_HINT.starts_with("Fast removes steady noise"));
    assert!(BEST_HINT.contains("dialogue in noise or over other voices"));
    assert!(MUSIC_HINT.contains("music") && MUSIC_HINT.contains("singing"));
    assert_eq!(MODE_HINTS.len(), MODES.len());
}
