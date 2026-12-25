//! Layer ▸ Audio ▸ Isolate Voice (`audio.isolateVoice*`, `engine/src/audio_cache.rs`)
//! with a stand-in separator. Every test imports its own footage path: the cache is process-wide.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, Mutex};

use effectcraft_effects::audio_voice;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_engine::audio_cache::{SeparateReq, Separator, set_separator};

/// A steady tone (L) and its negative (R).
struct Tone;

impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        let len = f.duration.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = if (0..len).contains(&j) { (j as f32 * 0.05).sin() * 0.4 } else { 0.0 };
                    [v, -v]
                })
                .collect(),
        )
    }
}

/// Halves its input and remembers the rates it was asked at.
struct Half(Mutex<Vec<u32>>);

impl Separator for Half {
    fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        self.0.lock().unwrap().push(req.rate);
        Ok(req.audio.iter().map(|v| v * 0.5).collect())
    }
}

/// The separator and the processed-audio queue are process-wide: these tests take turns with
/// `tests_audio_cache`'s.
fn turn() -> std::sync::MutexGuard<'static, ()> {
    crate::tests_audio_cache::pa_turn()
}

/// A comp with an audio layer per name in `paths` (footage `<path>`) and one solid.
fn scene(paths: &[&str]) -> (Session, ItemId, Vec<LayerId>, LayerId) {
    scene_of(paths, 3.0)
}

/// [`scene`] `secs` long.
fn scene_of(paths: &[&str], secs: f64) -> (Session, ItemId, Vec<LayerId>, LayerId) {
    let mut s = Session { footage: Arc::new(Tone), ..Default::default() };
    let cid =
        ItemId(s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 25, "duration": secs})).unwrap()["comp"].as_u64().unwrap());
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; the separated voice is compared with a plain layer's sound (no clip de-click)
    let mut ids = vec![];
    for path in paths {
        let f = Footage {
            path: (*path).into(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(25, 1),
            duration: Tick::from_seconds_f64(secs),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        };
        let item = Arc::make_mut(&mut s.project).add_item(path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
        ids.push(LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap()));
    }
    let solid = LayerId(s.execute("layer.newSolid", json!({"name": "Card", "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap());
    (s, cid, ids, solid)
}

fn voices(s: &Session, cid: ItemId, lid: LayerId) -> Vec<u64> {
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap().clone();
    l.props.group("effects").map(|g| g.groups().filter(|g| g.match_id == audio_voice::ID).map(|g| g.uid).collect()).unwrap_or_default()
}

fn effect_ids(s: &Session, cid: ItemId, lid: LayerId) -> Vec<String> {
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap().clone();
    l.props.group("effects").map(|g| g.groups().map(|g| g.match_id.clone()).collect()).unwrap_or_default()
}

#[test]
fn two_layers_get_one_instance_each_in_one_undo_step() {
    let _t = turn();
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    let (mut s, cid, ids, _) = scene(&["engine-voice-a.wav", "engine-voice-b.wav"]);
    // An EQ already on the first layer: Voice Isolation goes above it.
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[0].0], "effect": "ec.audio.eq"})).unwrap();
    let undo = s.history.undo.len();
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0, ids[1].0], "amount": 60})).unwrap();
    assert_eq!(r["added"], json!([true, true]), "{r}");
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(effect_ids(&s, cid, ids[0]), [audio_voice::ID, "ec.audio.eq"]);
    for lid in &ids {
        assert_eq!(voices(&s, cid, *lid).len(), 1);
    }
    // Again: the same instances, new values, no new effect.
    let r2 = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0, ids[1].0], "output": "background"})).unwrap();
    assert_eq!((r2["added"].clone(), r2["effects"].clone()), (json!([false, false]), r["effects"].clone()));
    let g = s.project.comp(cid).unwrap().layer(ids[1]).unwrap().props.find_group(r["effects"][1].as_u64().unwrap()).unwrap().clone();
    assert_eq!(g.prop("output").unwrap().value, effectcraft_project::Value::Enum(1));
    assert_eq!(g.prop("amount").unwrap().value, effectcraft_project::Value::Scalar(60.0));
    // Undo twice: the effects are gone (the cache stays, harmless).
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    for lid in &ids {
        assert!(voices(&s, cid, *lid).is_empty());
    }
    set_separator(None);
}

#[test]
fn the_separator_sees_the_mix_rate_and_status_lists_only_voice_isolation() {
    let _t = turn();
    let sep = Arc::new(Half(Mutex::new(vec![])));
    set_separator(Some(sep.clone()));
    let (mut s, cid, ids, _) = scene(&["engine-voice-rate.wav"]);
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[0].0], "effect": "ec.audio.noisereduction"})).unwrap();
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    assert!(r["build"]["chunks"].as_u64().unwrap() >= 1, "{r}");
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let seen = sep.0.lock().unwrap().clone();
    assert!(!seen.is_empty() && seen.iter().all(|r| *r == rate), "{seen:?} vs {rate}");
    let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
    let rows = st["effects"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{st}");
    assert_eq!((rows[0]["effectId"].as_str(), rows[0]["state"].as_str()), (Some(audio_voice::ID), Some("ready")));
    // The mix is the separator's voice, high-passed (the Voice output at 100 %).
    let n = 3 * rate as usize;
    let mix = |p: &effectcraft_project::Project| effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), None, cid, Tick::ZERO, n, rate);
    let wet = mix(&s.project);
    let mut off = (*s.project).clone();
    for l in &mut off.comp_mut(cid).unwrap().layers {
        for c in &mut l.props.sub_mut("effects").unwrap().children {
            if let Some(g) = c.as_group_mut().filter(|g| g.match_id == audio_voice::ID) {
                g.enabled = false;
            }
        }
    }
    let mut want: Vec<f32> = mix(&off).iter().map(|v| v * 0.5).collect();
    audio_voice::post(&mut want, 2, rate, &audio_voice::VoicePost { high_pass_hz: audio_voice::HIGH_PASS_HZ, deess: false });
    let (i, err) = wet.iter().zip(&want).enumerate().map(|(i, (a, b))| (i, (a - b).abs())).fold((0, 0f32), |m, x| if x.1 > m.1 { x } else { m });
    assert!(err <= 1e-5, "{err} at sample {i} of {}", wet.len());
    let c = s.execute("audio.isolateVoice.cancel", json!({"comp": cid.0})).unwrap();
    assert_eq!(c["effects"], r["effects"]);
    set_separator(None);
}

#[test]
fn layers_without_audio_are_skipped_and_none_left_is_an_error() {
    let _t = turn();
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    let (mut s, cid, ids, solid) = scene(&["engine-voice-skip.wav"]);
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0, solid.0]})).unwrap();
    assert_eq!(r["layers"], json!([ids[0].0]));
    assert!(r["note"].as_str().unwrap().contains("Card"), "{r}");
    let e = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [solid.0]})).unwrap_err();
    assert!(e.to_string().contains("no audio") || e.to_string().contains("has audio"), "{e}");
    let e = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "output": "music"})).unwrap_err();
    assert!(e.to_string().contains("output"), "{e}");
    // The menu row's enabled(): a selected layer with audio.
    s.execute("layer.select", json!({"layers": [solid.0]})).unwrap();
    assert!(!s.is_enabled("audio.isolateVoice"));
    s.execute("layer.select", json!({"layers": [ids[0].0]})).unwrap();
    assert!(s.is_enabled("audio.isolateVoice"));
    let row = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == "audio.isolateVoice").expect("menu row");
    assert_eq!((row.0, row.1.label.as_str()), (vec!["AI".to_string()], "Isolate Voice"));
    // regression: no layers named and only the solid selected said "none of the
    // layers has audio" although the clip has: then every layer with audio.
    s.execute("layer.select", json!({"layers": [solid.0]})).unwrap();
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0})).unwrap();
    assert_eq!(r["layers"], json!([ids[0].0]), "{r}");
    set_separator(None);
}

/// `mode: "best"` picks Voice Isolation Best (popup index 1); a call without a mode
/// keeps it; an unknown mode names both.
#[test]
fn isolate_voice_takes_best_and_keeps_it() {
    let _t = turn();
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    let (mut s, cid, ids, _) = scene(&["engine-voice-best.wav"]);
    let mode = |s: &Session, uid: u64| s.project.comp(cid).unwrap().layer(ids[0]).unwrap().props.find_group(uid).unwrap().prop("mode").unwrap().value.clone();
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "Best"})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    assert_eq!(mode(&s, uid), effectcraft_project::Value::Enum(1));
    s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "amount": 50})).unwrap();
    assert_eq!(mode(&s, uid), effectcraft_project::Value::Enum(1), "no mode: kept");
    s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "fast"})).unwrap();
    assert_eq!(mode(&s, uid), effectcraft_project::Value::Enum(0));
    let e = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "loud"})).unwrap_err().to_string();
    assert!(e.contains("fast, best or music"), "{e}"); // music
    set_separator(None);
}

/// Voice Isolation's entries hold the voice and its dereverbed twin (four samples
/// a frame) in both key domains: at Dereverb 0 the mix is the separator's voice (high-passed) as
/// before; moving Dereverb re-mixes from the same entries (no new separation, still ready).
#[test]
fn dereverb_is_live_over_four_sample_entries_in_both_modes() {
    let _t = turn();
    let sep = Arc::new(Half(Mutex::new(vec![])));
    set_separator(Some(sep.clone()));
    let (mut s, cid, ids, _) = scene(&["engine-voice-dereverb-src.wav", "engine-voice-dereverb-layer.wav"]);
    // Layer mode on the second layer: an EQ before Voice Isolation.
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[1].0], "effect": "ec.audio.eq"})).unwrap();
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[1].0], "effect": audio_voice::ID})).unwrap();
    s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    s.execute("audio.buildCache", json!({"comp": cid.0, "layers": [ids[1].0], "wait": true})).unwrap();
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let modes: Vec<String> = effectcraft_render::audio::processed_audio::plans(&s.project, cid, rate).iter().map(|p| p.mode.id().to_string()).collect();
    let mut modes = modes;
    modes.sort();
    assert_eq!(modes, ["layer", "source"]);
    let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
    assert!(st["effects"].as_array().unwrap().iter().all(|r| r["state"] == "ready"), "{st}");
    let n = 3 * rate as usize;
    let mix = |p: &effectcraft_project::Project| effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), None, cid, Tick::ZERO, n, rate);
    let set_all = |p: &mut effectcraft_project::Project, f: &dyn Fn(&mut effectcraft_project::PropGroup)| {
        for l in &mut p.comp_mut(cid).unwrap().layers {
            for c in &mut l.props.sub_mut("effects").unwrap().children {
                if let Some(g) = c.as_group_mut().filter(|g| g.match_id == audio_voice::ID) {
                    f(g);
                }
            }
        }
    };
    let wet = mix(&s.project);
    let mut off = (*s.project).clone();
    set_all(&mut off, &|g| g.enabled = false);
    let mut want: Vec<f32> = mix(&off).iter().map(|v| v * 0.5).collect();
    audio_voice::post(&mut want, 2, rate, &audio_voice::VoicePost { high_pass_hz: audio_voice::HIGH_PASS_HZ, deess: false });
    let err = wet.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err <= 1e-5, "dereverb 0: {err}");
    // Dereverb 100 %: the same entries, another mix.
    let calls = sep.0.lock().unwrap().len();
    let mut dv = (*s.project).clone();
    set_all(&mut dv, &|g| {
        if let Some(p) = g.prop_mut("dereverb") {
            p.value = effectcraft_project::Value::Scalar(100.0);
        }
    });
    let keys = |p: &effectcraft_project::Project| effectcraft_render::audio::processed_audio::plans(p, cid, rate).iter().map(|p| p.key(0)).collect::<Vec<_>>();
    assert_eq!(keys(&dv), keys(&s.project), "dereverb isn't a key parameter");
    let wet_dv = mix(&dv);
    assert_eq!(wet_dv.len(), wet.len());
    assert!(wet_dv.iter().all(|v| v.is_finite()));
    assert_eq!(sep.0.lock().unwrap().len(), calls, "no new separation");
    set_separator(None);
}

/// Restore on turns De-ess on in the same undo step (the Effect Controls row goes
/// through `audio.isolateVoice.restore` too); a De-ess changed afterwards keeps its value.
#[test]
fn the_de_ess_default_follows_restore_in_one_undo_step() {
    let _t = turn();
    let (mut s, cid, ids, _) = scene(&["engine-voice-restore.wav"]);
    let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[0].0], "effect": audio_voice::ID})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    let get = |s: &Session, id: &str| s.project.comp(cid).unwrap().layer(ids[0]).unwrap().props.find_group(uid).unwrap().prop(id).unwrap().clone();
    assert_eq!(get(&s, "restore").value, effectcraft_project::Value::Enum(0));
    assert_eq!(get(&s, "deess").value, effectcraft_project::Value::Bool(false));
    // The Effect Controls row's `prop.set` of Restore is rerouted.
    let restore_uid = get(&s, "restore").uid;
    let (cmd, params) = effectcraft_engine::audio_cache::restore_action(&s, ids[0].0, restore_uid, &json!(1)).expect("a Voice Isolation restore row");
    assert_eq!(cmd, "audio.isolateVoice.restore");
    assert!(effectcraft_engine::audio_cache::restore_action(&s, ids[0].0, get(&s, "amount").uid, &json!(50)).is_none());
    let undo = s.history.undo.len();
    let out = s.execute(&cmd, params).unwrap();
    assert_eq!((out["restore"].as_bool(), out["deess"].as_bool()), (Some(true), Some(true)), "{out}");
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(get(&s, "restore").value, effectcraft_project::Value::Enum(1));
    assert_eq!(get(&s, "deess").value, effectcraft_project::Value::Bool(true));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(get(&s, "restore").value, effectcraft_project::Value::Enum(0));
    assert_eq!(get(&s, "deess").value, effectcraft_project::Value::Bool(false), "undone together");
    s.execute("edit.redo", json!({})).unwrap();
    // De-ess turned off afterwards stays off; Restore off leaves it alone.
    s.execute("prop.set", json!({"layer": ids[0].0, "prop": get(&s, "deess").uid, "value": false})).unwrap();
    let off = s.execute("audio.isolateVoice.restore", json!({"comp": cid.0, "layer": ids[0].0, "effect": uid, "on": false})).unwrap();
    assert_eq!((off["restore"].as_bool(), off["deess"].as_bool()), (Some(false), Some(false)));
    let e = s.execute("audio.isolateVoice.restore", json!({"comp": cid.0, "layer": ids[0].0, "effect": 999_999, "on": true})).unwrap_err();
    assert!(e.to_string().contains("Voice Isolation"), "{e}");
}

/// Halves the voice it is given (a stand-in for Sidon).
struct HalfRestore;

impl effectcraft_effects::audio_rack::cached::Restorer for HalfRestore {
    fn restore(&self, req: &effectcraft_effects::audio_rack::cached::RestoreReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        Ok(req.audio.iter().map(|v| v * 0.5).collect())
    }
}

/// With Restore on, the entries carry the separated voice too (six samples a
/// frame, in both key domains): Background is the dry input minus the separated voice, not minus
/// the restored one, and Voice is the restored voice.
#[test]
fn restore_keeps_the_background_of_the_separated_voice_in_both_modes() {
    let _t = turn();
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    effectcraft_effects::audio_rack::cached::set_restorer(Some(Arc::new(HalfRestore)));
    let (mut s, cid, ids, _) = scene(&["engine-voice-restore-src.wav", "engine-voice-restore-layer.wav"]);
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[1].0], "effect": "ec.audio.eq"})).unwrap();
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [ids[1].0], "effect": audio_voice::ID})).unwrap();
    s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    let set_all = |p: &mut effectcraft_project::Project, f: &dyn Fn(&mut effectcraft_project::PropGroup)| {
        for l in &mut p.comp_mut(cid).unwrap().layers {
            for c in &mut l.props.sub_mut("effects").unwrap().children {
                if let Some(g) = c.as_group_mut().filter(|g| g.match_id == audio_voice::ID) {
                    f(g);
                }
            }
        }
    };
    let pick = |id: &'static str, v: effectcraft_project::Value| {
        move |g: &mut effectcraft_project::PropGroup| {
            if let Some(p) = g.prop_mut(id) {
                p.value = v.clone();
            }
        }
    };
    let mut on = (*s.project).clone();
    set_all(&mut on, &pick("restore", effectcraft_project::Value::Enum(1)));
    s.project = Arc::new(on);
    s.execute("audio.buildCache", json!({"comp": cid.0, "layers": [ids[0].0, ids[1].0], "wait": true})).unwrap();
    let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
    assert!(st["effects"].as_array().unwrap().iter().all(|r| r["state"] == "ready"), "{st}");
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let n = 3 * rate as usize;
    let mix = |p: &effectcraft_project::Project| effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), None, cid, Tick::ZERO, n, rate);
    let mut off = (*s.project).clone();
    set_all(&mut off, &|g| g.enabled = false);
    let dry = mix(&off);
    let post = |x: Vec<f32>| {
        let mut x = x;
        audio_voice::post(&mut x, 2, rate, &audio_voice::VoicePost { high_pass_hz: audio_voice::HIGH_PASS_HZ, deess: false });
        x
    };
    let max_err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    // Voice: the restored voice (the dry mix's two layers each halved twice), high-passed.
    let voice = mix(&s.project);
    let want_voice = post(dry.iter().map(|v| v * 0.25).collect());
    assert!(max_err(&voice, &want_voice) <= 1e-5, "voice: {}", max_err(&voice, &want_voice));
    // Background: dry − the separated voice.
    let mut bg = (*s.project).clone();
    set_all(&mut bg, &pick("output", effectcraft_project::Value::Enum(1)));
    let sep = post(dry.iter().map(|v| v * 0.5).collect());
    let want_bg: Vec<f32> = dry.iter().zip(&sep).map(|(d, v)| d - v).collect();
    assert!(max_err(&mix(&bg), &want_bg) <= 1e-5, "background: {}", max_err(&mix(&bg), &want_bg));
    set_separator(None);
    effectcraft_effects::audio_rack::cached::set_restorer(None);
}

/// A Best instance saved before Best switched to ClearVoice opens as Best (index 1)
/// and renders with the request Best always sent (`htdemucs`, `best`: the worker's Best is now the
/// network, then ClearVoice); its cache key is the new one, so the old DFN3 voice is not reused.
#[test]
fn a_saved_best_instance_opens_as_best_and_asks_for_best() {
    let _t = turn();
    struct Asked(Mutex<Vec<(String, String)>>);
    impl Separator for Asked {
        fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
            self.0.lock().unwrap().push((req.model.to_string(), req.mode.to_string()));
            Ok(req.audio.iter().map(|v| v * 0.5).collect())
        }
    }
    let sep = Arc::new(Asked(Mutex::new(vec![])));
    set_separator(Some(sep.clone()));
    let (mut s, cid, ids, _) = scene(&["engine-voice-saved-best.wav"]);
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "best", "wait": true})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    assert_eq!(sep.0.lock().unwrap().first().cloned(), Some(("htdemucs".to_string(), "best".to_string())), "{r}");
    // Saved and opened again.
    s.project = Arc::new(effectcraft_project::Project::from_json(&s.project.to_json()).unwrap());
    let g = s.project.comp(cid).unwrap().layer(ids[0]).unwrap().props.find_group(uid).unwrap().clone();
    assert_eq!(g.prop("mode").unwrap().value, effectcraft_project::Value::Enum(1));
    assert_eq!(audio_voice::MODES[1], "Best");
    assert_eq!(audio_voice::MODE_KEYS[1], "htdemucs-vocals+clearvoice");
    // The reopened instance renders (or finds rendered) its Best voice; every request is Best's.
    let b = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    assert!(b["build"]["failed"].as_array().is_some_and(Vec::is_empty), "{b}");
    let asked = sep.0.lock().unwrap().clone();
    assert!(!asked.is_empty() && asked.iter().all(|a| a == &("htdemucs".to_string(), "best".to_string())), "{asked:?}");
    set_separator(None);
}

/// regression: on a small card the worker ran Fast for Best and said so only in its own
/// log; the audio job finished quietly as "Processed N audio chunk(s)". The fallback now reaches
/// the job's message and toast (and the job announces itself though it started quiet).
#[test]
fn best_that_ran_fast_says_so() {
    use effectcraft_effects::audio_rack::cached::{FELL_BACK, note_fell_back};
    let _t = turn();
    struct RanFast;
    impl Separator for RanFast {
        fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
            note_fell_back();
            Ok(req.audio.iter().map(|v| v * 0.5).collect())
        }
    }
    set_separator(Some(Arc::new(RanFast)));
    let (mut s, cid, ids, _) = scene(&["engine-voice-ran-fast.wav"]);
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "best", "wait": true})).unwrap();
    assert_eq!(r["build"]["note"].as_str(), Some(FELL_BACK), "{r}");
    assert!(r["build"]["toast"].as_str().is_some_and(|t| t.ends_with(FELL_BACK)), "{r}");
    // Its chunks were stored as Fast's, where the Best instance now finds them.
    let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
    assert!(st["effects"].as_array().unwrap().iter().all(|r| r["state"] == "ready"), "{st}");
    let again = s.execute("audio.buildCache", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    assert_eq!(again["chunks"], 0, "{again}");
    // A session where Best runs (a card with room): Fast's sound is not Best's.
    effectcraft_effects::audio_rack::cached::reset_best_runs_fast();
    let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
    assert!(st["effects"].as_array().unwrap().iter().all(|r| r["state"] != "ready"), "Best is made again: {st}");
    // A separator that ran what it was asked: no note.
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    let (mut s, cid, ids, _) = scene(&["engine-voice-ran-best.wav"]);
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "best", "wait": true})).unwrap();
    assert!(r["build"]["note"].is_null() && r["build"]["toast"].as_str().is_some_and(|t| !t.contains("Fast")), "{r}");
    // Plain words, no "audio chunk(s)".
    assert_eq!(r["build"]["toast"], effectcraft_engine::audio_cache::READY, "{r}");
    set_separator(None);
    effectcraft_effects::audio_rack::cached::reset_best_runs_fast();
}

/// regression: on a 6 GB card Voice Isolation Best runs Fast. After the first chunk
/// fell back the effect keyed Best as Fast, and every later chunk was stored nowhere (its key
/// equalled the request's and was skipped): status showed 1 of n chunks ready and the export
/// stopped ("processed audio … isn't ready"). Every chunk is now stored where the reader looks,
/// the build, status and export readiness agree, and so they do after reopening the project.
#[test]
fn best_that_runs_fast_is_ready_in_every_chunk_and_after_reopening() {
    use effectcraft_effects::audio_rack::cached::{note_fell_back, reset_best_runs_fast};
    let _t = turn();
    reset_best_runs_fast();
    struct RanFast;
    impl Separator for RanFast {
        fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
            note_fell_back();
            Ok(req.audio.iter().map(|v| v * 0.5).collect())
        }
    }
    set_separator(Some(Arc::new(RanFast)));
    let (mut s, cid, ids, _) = scene_of(&["engine-voice-ran-fast-long.wav"], 75.0);
    let r = s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [ids[0].0], "mode": "best", "wait": true})).unwrap();
    assert!(r["build"]["chunks"].as_u64().unwrap() >= 3, "{r}");
    let ready = |s: &mut Session| {
        let st = s.execute("audio.isolateVoice.status", json!({"comp": cid.0})).unwrap();
        st["effects"].as_array().unwrap().iter().all(|r| r["state"] == "ready")
    };
    assert!(ready(&mut s), "every chunk is found after a fallback in chunk 1");
    let again = s.execute("audio.buildCache", json!({"comp": cid.0, "layers": [ids[0].0], "wait": true})).unwrap();
    assert_eq!(again["chunks"], 0, "nothing left to build: {again}");
    // The export's step builds nothing more and finds every chunk.
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let span = [(cid, Tick::ZERO, Tick::from_seconds_f64(75.0))];
    let built = effectcraft_render::audio::processed_audio::prepare(&s.project, s.footage.as_ref(), None, &span, rate, &mut |_| {}, &|| false).unwrap();
    assert_eq!(built, 0);
    // Reopened in a new session (the flag starts unset): the export builds what it can't find,
    // and status agrees afterwards.
    reset_best_runs_fast();
    s.project = Arc::new(effectcraft_project::Project::from_json(&s.project.to_json()).unwrap());
    effectcraft_render::audio::processed_audio::prepare(&s.project, s.footage.as_ref(), None, &span, rate, &mut |_| {}, &|| false).unwrap();
    assert!(ready(&mut s), "ready after reopening");
    set_separator(None);
    reset_best_runs_fast();
}

/// On a sequence clip the separated voice goes through the same gain
/// path as any live effect: the clip's sound is processed first and its de-click ramp applied
/// after, to the processed sound, as the mix does for every chain (`audio.rs` `add_layer`). This
/// clip is a whole file: its start is the file's own (no ramp); with an effect on it the out edge
/// keeps its 5 ms ramp (an effect's tail could still sound there).
#[test]
fn the_separated_voice_takes_the_clips_de_click_after_it() {
    let _t = turn();
    set_separator(Some(Arc::new(Half(Mutex::new(vec![])))));
    let secs = 3.0;
    let mut s = Session { footage: Arc::new(Tone), ..Default::default() };
    let cid =
        ItemId(s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 25, "duration": secs})).unwrap()["comp"].as_u64().unwrap());
    let f = Footage {
        path: "engine-voice-declick.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(secs),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("engine-voice-declick.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    assert!(s.project.comp(cid).unwrap().layer(lid).unwrap().clip.is_some(), "a sequence clip");
    s.execute("audio.isolateVoice", json!({"comp": cid.0, "layers": [lid.0], "wait": true})).unwrap();
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let n = (secs * f64::from(rate)) as usize;
    let mix = |p: &effectcraft_project::Project| effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), None, cid, Tick::ZERO, n, rate);
    let wet = mix(&s.project);
    let mut off = (*s.project).clone();
    for c in &mut off.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("effects").unwrap().children {
        if let Some(g) = c.as_group_mut() {
            g.enabled = false;
        }
    }
    // Without an effect the whole file plays as it is, no ramp at either end.
    let dry = mix(&off);
    let raw: Vec<f32> = (0..n).flat_map(|j| [(j as f32 * 0.05).sin() * 0.4, -(j as f32 * 0.05).sin() * 0.4]).collect();
    let d = dry.iter().zip(&raw).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(d <= 1e-6, "the whole file is ramped: {d}");
    // With it: the voice (half, high-passed), then the out edge's ramp over the processed sound.
    let mut want: Vec<f32> = dry.iter().map(|v| v * 0.5).collect();
    audio_voice::post(&mut want, 2, rate, &audio_voice::VoicePost { high_pass_hz: audio_voice::HIGH_PASS_HZ, deess: false });
    let r = ((i64::from(rate) * 5 + 500) / 1000).max(1) as usize;
    for (k, f) in want.chunks_mut(2).enumerate() {
        let g = ((n - k) as f32 / (r + 1) as f32).min(1.0);
        f[0] *= g;
        f[1] *= g;
    }
    let (i, err) = wet.iter().zip(&want).enumerate().map(|(i, (a, b))| (i, (a - b).abs())).fold((0, 0f32), |m, x| if x.1 > m.1 { x } else { m });
    assert!(err <= 1e-5, "{err} at sample {i} of {}", wet.len());
    set_separator(None);
}
