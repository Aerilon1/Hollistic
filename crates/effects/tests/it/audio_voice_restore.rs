//! Voice Isolation's Restore with a stand-in restorer.

use std::cell::RefCell;

use effectcraft_effects::Params;
use effectcraft_effects::audio_dereverb::dereverb_interleaved;
use effectcraft_effects::audio_rack::cached::{AudioJob, CachedAudio, RestoreReq, SeparateReq};
use effectcraft_effects::audio_rack::{RackEffect, Step};
use effectcraft_effects::audio_voice::{OUTPUTS, RESTORE, VOICE_ISOLATION, VoicePost, post, restores, side_by_side, stems};
use effectcraft_project::Value;

/// Separation keeps 60 %; the restorer adds 0.01 and records what it got, in call order.
#[derive(Default)]
struct Job {
    calls: RefCell<Vec<(&'static str, Vec<f32>)>>,
}
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
    fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
        self.calls.borrow_mut().push(("separate", req.audio.to_vec()));
        Ok(req.audio.iter().map(|v| v * 0.6).collect())
    }
    fn restore(&self, req: &RestoreReq) -> Result<Vec<f32>, String> {
        self.calls.borrow_mut().push(("restore", req.audio.to_vec()));
        Ok(req.audio.iter().map(|v| v + 0.01).collect())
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
    (0..9_600).map(|i| (i as f32 * 0.019).sin() * 0.4 + ((i * 41 % 29) as f32 / 29.0 - 0.5) * 0.2).collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn restore_is_appended_off_by_default_and_keyed() {
    assert_eq!(RESTORE, ["Off", "On"]);
    let spec = VOICE_ISOLATION.spec();
    assert_eq!(spec.params.last().map(|p| p.id), Some("restore"));
    let off = steps(&[]);
    let on = steps(&[("restore", Value::Enum(1))]);
    assert!(!restores(&off[0].params) && restores(&on[0].params));
    assert!(VOICE_ISOLATION.key_params().contains(&"restore"));
    assert_eq!(VOICE_ISOLATION.model(&off[0].params).as_deref(), Some("dfn3"));
    assert_eq!(VOICE_ISOLATION.model(&on[0].params).as_deref(), Some("dfn3+sidon"));
}

#[test]
fn restore_off_renders_the_dereverb_entry_byte_for_byte() {
    let job = Job::default();
    let st = steps(&[]);
    let got = VOICE_ISOLATION.render(&job, &dry(), 48_000, &st).unwrap();
    assert!(job.calls.borrow().iter().all(|(c, _)| *c == "separate"), "no restore call");
    let mut voice: Vec<f32> = dry().iter().map(|v| v * 0.6).collect();
    post(&mut voice, 2, 48_000, &VoicePost { high_pass_hz: 80.0, deess: false });
    let want = side_by_side(&voice, &dereverb_interleaved(&voice, 2, 48_000, 0));
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn restore_runs_after_separation_and_before_the_high_pass() {
    let job = Job::default();
    let st = steps(&[("restore", Value::Enum(1))]);
    let got = VOICE_ISOLATION.render(&job, &dry(), 48_000, &st).unwrap();
    let calls = job.calls.borrow();
    assert_eq!(calls.iter().map(|(c, _)| *c).collect::<Vec<_>>(), ["separate", "restore"]);
    let separated: Vec<f32> = dry().iter().map(|v| v * 0.6).collect();
    assert_eq!(bits(&calls[1].1), bits(&separated), "the restorer gets the separated voice");
    let mut voice: Vec<f32> = separated.iter().map(|v| v + 0.01).collect();
    post(&mut voice, 2, 48_000, &VoicePost { high_pass_hz: 80.0, deess: false });
    // And the separated voice (high-passed too) the background is taken from.
    let mut sv = separated.clone();
    post(&mut sv, 2, 48_000, &VoicePost { high_pass_hz: 80.0, deess: false });
    assert_eq!(VOICE_ISOLATION.channels(&st[0].params), 6);
    let want = stems(&[&voice, &dereverb_interleaved(&voice, 2, 48_000, 0), &sv]);
    assert_eq!(bits(&got), bits(&want));
}

/// A rebuilt voice doesn't cancel the original, so the background with Restore on is
/// the dry input minus the separated voice (as with Restore off), not minus the restored one (that
/// kept the voice in Background, and Both at 0 dB was the dry input, Restore unheard).
#[test]
fn restore_takes_the_background_from_the_separated_voice() {
    let job = Job::default();
    let render = |restore: u32| VOICE_ISOLATION.render(&job, &dry(), 48_000, &steps(&[("restore", Value::Enum(restore))])).unwrap();
    let (off, on) = (render(0), render(1));
    let mix = |entry: &[f32], restore: u32, output: u32| {
        let mut o = vec![0.0; dry().len()];
        VOICE_ISOLATION.mix(&dry(), entry, &steps(&[("restore", Value::Enum(restore)), ("output", Value::Enum(output))]), &mut o);
        o
    };
    assert_eq!(OUTPUTS[1], "Background");
    assert_eq!(bits(&mix(&on, 1, 1)), bits(&mix(&off, 0, 1)), "the background doesn't move with Restore");
    // Both at 0 dB: the restored voice over that background.
    let voice: Vec<f32> = on.chunks(6).flat_map(|f| f[..2].to_vec()).collect();
    let bg = mix(&off, 0, 1);
    let both = mix(&on, 1, 2);
    let err = both.iter().zip(voice.iter().zip(&bg)).map(|(o, (v, b))| (o - (v + b)).abs()).fold(0f32, f32::max);
    assert!(err <= 1e-6, "{err}");
    let dry_err = both.iter().zip(dry()).map(|(o, d)| (o - d).abs()).fold(0f32, f32::max);
    assert!(dry_err > 1e-3, "Both isn't the dry input with Restore on");
}

#[test]
fn restore_without_a_restorer_or_with_a_short_answer_fails() {
    struct Plain;
    impl AudioJob for Plain {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            Ok(req.audio.to_vec())
        }
    }
    effectcraft_effects::audio_rack::cached::set_restorer(None);
    let st = steps(&[("restore", Value::Enum(1))]);
    let e = VOICE_ISOLATION.render(&Plain, &dry(), 48_000, &st).unwrap_err();
    assert!(e.contains("Restore"), "{e}");
    struct Short;
    impl AudioJob for Short {
        fn progress(&self, _: f32) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
            Ok(req.audio.to_vec())
        }
        fn restore(&self, _: &RestoreReq) -> Result<Vec<f32>, String> {
            Ok(vec![0.0; 4])
        }
    }
    assert!(VOICE_ISOLATION.render(&Short, &dry(), 48_000, &st).unwrap_err().contains("restorer returned"));
}
