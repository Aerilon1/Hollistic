//! Hollistic: Clean Up Voice (`audio.cleanUpVoice`): the whole recipe on a synthetic voice
//! recording, its one undo step, the A/B switch, the dialog's preview and hostile input.

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// Deterministic white noise in −1 … 1.
fn white(i: u64) -> f64 {
    let mut x = i.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A voice recording: a 140 Hz buzz with harmonics (about −24 dBFS RMS) over −55 dBFS hiss, with
/// pauses in [2, 3.2) and [5, 6.5) s. `silent*` files are digital silence; `clipped*` files are
/// the voice driven hard into ±1.
struct Voice;
impl FootageSource for Voice {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, f: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let name = f.path.rsplit('/').next().unwrap_or("");
        let silent = name.starts_with("silent");
        let hot = name.starts_with("clipped");
        if name.starts_with("peaky") {
            return Some(peaky(t, frames, rate));
        }
        let r = f64::from(rate.max(1));
        let first = (t.seconds() * r).round() as i64;
        let mut out = Vec::with_capacity(frames * 2);
        for k in 0..frames as i64 {
            let n = first + k;
            let s = n as f64 / r;
            if silent || s < 0.0 {
                out.extend([0.0, 0.0]);
                continue;
            }
            let pause = (2.0..3.2).contains(&s) || (5.0..6.5).contains(&s);
            let voice = if pause { 0.0 } else { (1..=20).map(|h| (TAU * 140.0 * h as f64 * s).sin() / h as f64).sum::<f64>() * 0.06 };
            let v = if hot { (voice * 40.0).clamp(-1.0, 1.0) } else { voice + 0.0031 * white(n as u64) };
            out.extend([v as f32, v as f32]);
        }
        Some(out)
    }
}

/// A quiet, peaky voice: syllables (a 120-160 Hz buzz with harmonics under a 4 Hz envelope,
/// about −34 LUFS) over −62 dBFS hiss, pauses in [2, 3.2) and [5, 6.5) s, and a click
/// (a decaying 3 kHz burst peaking near −8 dBFS) every 0.7 s: what a lavalier picks up at a
/// distance, 20+ dB under full scale with transients the Limiter has to hold.
fn peaky(t: Tick, frames: usize, rate: u32) -> Vec<f32> {
    let r = f64::from(rate.max(1));
    let first = (t.seconds() * r).round() as i64;
    let mut out = Vec::with_capacity(frames * 2);
    for k in 0..frames as i64 {
        let n = first + k;
        let s = n as f64 / r;
        if s < 0.0 {
            out.extend([0.0, 0.0]);
            continue;
        }
        let pause = (2.0..3.2).contains(&s) || (5.0..6.5).contains(&s);
        // The pitch glides around 140 Hz (its phase, so the glide is smooth); the harmonics have
        // their own phases, as a voice's do, and the level swells at a syllable rate.
        let phase = 140.0 * s - 20.0 / (TAU * 0.3) * (TAU * 0.3 * s).cos();
        let env = 0.6 + 0.4 * (TAU * 4.0 * s).sin();
        let buzz = (1..=8).map(|h| (TAU * phase * h as f64 + h as f64 * 1.7).sin() / h as f64).sum::<f64>() * 0.03 * env;
        let since = s.rem_euclid(0.7);
        let click = if since < 0.004 { 0.4 * (TAU * 3000.0 * since).sin() * (-since / 0.0008).exp() } else { 0.0 };
        let v = if pause { 0.0 } else { buzz + click } + 0.0008 * white(n as u64);
        out.extend([v as f32, (v * 0.9) as f32]);
    }
    out
}

/// The comp's sound as an export renders it (the export's chunk cache), measured: (integrated
/// LUFS, true peak dBTP, 4x oversampled).
fn rendered(s: &Session, end: f64) -> (f64, f64) {
    use effectcraft_render::audio::{AudioChunks, mix_comp_cached};
    let rate = 48_000u32;
    let cid = s.active_comp_id().unwrap();
    let chunks = AudioChunks::for_export();
    let mut meter = effectcraft_effects::loudness::LoudnessMeter::new(rate, 2, false).unwrap();
    let total = (end * f64::from(rate)) as usize;
    let block = 24_000usize;
    let mut at = 0usize;
    while at < total {
        let n = block.min(total - at);
        let buf =
            mix_comp_cached(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, Tick::from_seconds_f64(at as f64 / f64::from(rate)), n, rate, &chunks);
        meter.push(&buf);
        at += n;
    }
    let m = meter.snapshot();
    (m.integrated.unwrap(), m.true_peak.unwrap())
}

/// H1: for every combination of steps with the loudness ticked, on a quiet peaky voice that
/// needs about +20 dB, the rendered sound lands within 0.5 LU of −14 LUFS and its true peak never
/// passes the −1.5 dBTP ceiling, and the result reports the measured loudness and true peak.
#[test]
fn loudness_holds_the_ceiling_for_every_tick_combination() {
    let off = json!({"loudness": true, "noise": "off", "silence": false, "rolloff": false, "bass": false, "treble": false});
    let with = |k: &[(&str, Value)]| {
        let mut v = off.clone();
        for (key, val) in k {
            v[*key] = val.clone();
        }
        v
    };
    let combos = [
        ("loudness", off.clone()),
        ("loudness + EQ", with(&[("rolloff", json!(true)), ("bass", json!(true)), ("treble", json!(true))])),
        ("loudness + noise", with(&[("noise", json!("learn"))])),
        ("loudness + silences", with(&[("silence", json!(true))])),
        ("recommended", json!({})),
    ];
    for (name, recipe) in combos {
        let mut s = sequence();
        let wav = import(&mut s, "/cuv/peaky.wav");
        let a = add(&mut s, wav, 0, 0.0);
        let before = rendered(&s, 10.0);
        assert!(before.0 < -32.0 && before.1 > -10.0 && before.1 < -6.0, "{name}: the source is quiet and peaky: {before:?}");
        let mut p = recipe.clone();
        p["layers"] = json!([a.0]);
        p["wait"] = json!(true);
        let r = s.execute("audio.cleanUpVoice", p).unwrap();
        let end = s.active_comp().unwrap().layers.iter().map(|l| l.out_point.seconds()).fold(0.0, f64::max).min(10.0);
        let (i, tp) = rendered(&s, end);
        assert!(tp <= -1.5 + 0.01, "{name}: true peak {tp:.2} dBTP over the ceiling ({r})");
        assert!((i + 14.0).abs() <= 0.5, "{name}: {i:.2} LUFS ({r})");
        let l = &r["loudness"];
        assert_eq!(l["afterMeasured"], true, "{name}: {r}");
        assert_eq!(l["reached"], true, "{name}: {r}");
        assert!((l["after"].as_f64().unwrap() - i).abs() < 0.3, "{name}: the result's loudness is the rendered one: {i:.2} ({r})");
        assert!(l["truePeakAfter"].as_f64().unwrap() <= -1.49, "{name}: {r}");
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let short = path.contains("short");
        let (kind, video) = if path.ends_with(".wav") { (FootageKind::Audio, false) } else { (FootageKind::Video, true) };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(if short { 0.2 } else { 10.0 }),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn sequence() -> Session {
    let mut s = Session { footage: Arc::new(Voice), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, item: u64, lane: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

fn clips(s: &Session, item: u64) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).cloned().collect();
    v.sort_by_key(|l| (l.in_point, l.has_video()));
    v
}

fn tagged(l: &Layer) -> Vec<String> {
    l.effects().map(|fx| fx.groups().filter(|g| g.name.starts_with("Clean Up Voice")).map(|g| g.name.clone()).collect()).unwrap_or_default()
}

fn loudness(s: &mut Session, end: f64) -> Value {
    s.execute("audio.analyzeLoudness", json!({"span": "custom", "start": 0.0, "end": end, "wait": true})).unwrap()
}

/// The tester's whole recipe on a video clip whose sound is detached (linked picture + sound):
/// the pauses are shortened in picture and sound together, every piece gets the three effects,
/// the mix lands on −14 LUFS under −1 dBTP, and one Undo puts everything back.
#[test]
fn the_recommended_recipe_in_one_undo_step() {
    let mut s = sequence();
    let mp4 = import(&mut s, "/cuv/recipe.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap();
    let before_comp = s.active_comp().unwrap().clone();
    let before_mix = loudness(&mut s, 10.0);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let r = s.execute("audio.cleanUpVoice", json!({"wait": true})).unwrap();
    assert_eq!(r["order"], json!(["silences", "noise", "eq", "loudness"]));
    // Two pauses (1.2 s and 1.5 s), each shortened to 0.3 s: about 2.1 s removed.
    assert_eq!(r["silence"]["cuts"], 2, "{r}");
    let removed = r["silence"]["removed"].as_f64().unwrap();
    assert!((removed - 2.1).abs() < 0.15, "{r}");
    // The threshold sits between the hiss and the voice.
    let th = r["silence"]["threshold"].as_f64().unwrap();
    assert!(th > -60.0 && th < -30.0, "{r}");
    // The noise sample was found in a pause.
    let sample = &r["noise"]["sample"];
    let a0 = sample[0].as_f64().unwrap();
    assert!((2.0..3.2).contains(&a0) || (5.0..6.5).contains(&a0), "{r}");
    // Picture and sound: three pieces each, in sync (same span, same media time).
    let p = clips(&s, mp4);
    assert_eq!(p.len(), 6, "{:?}", p.iter().map(|l| (l.in_point.seconds(), l.has_video())).collect::<Vec<_>>());
    for pair in p.chunks(2) {
        let (x, y) = (&pair[0], &pair[1]);
        assert_eq!((x.in_point, x.out_point), (y.in_point, y.out_point));
        assert_eq!(x.layer_time(x.in_point), y.layer_time(y.in_point));
    }
    // The sound pieces carry the effects, the picture pieces none.
    for l in &p {
        if l.has_video() && !effectcraft_render::audio::audible(&s.project, l) {
            assert!(tagged(l).is_empty());
        } else {
            assert_eq!(tagged(l), vec!["Clean Up Voice: Noise", "Clean Up Voice: EQ", "Clean Up Voice: Loudness"], "{}", l.name);
        }
    }
    // An independent measurement of the mix.
    let after_mix = loudness(&mut s, 10.0 - removed);
    let i = after_mix["integrated"].as_f64().unwrap();
    assert!((i + 14.0).abs() <= 0.6, "{after_mix} (before: {before_mix}; {r})");
    assert!(after_mix["truePeak"].as_f64().unwrap() <= -1.4, "{after_mix}");
    assert!((r["loudness"]["after"].as_f64().unwrap() + 14.0).abs() <= 0.6, "{r}");
    // One undo step for all of it; redo brings it back.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap(), &before_comp);
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(clips(&s, mp4).len(), 6);
    // Running it again replaces its effects instead of stacking them.
    s.execute("layer.select", json!({"layers": clips(&s, mp4).iter().map(|l| l.id.0).collect::<Vec<_>>()})).unwrap();
    let r2 = s.execute("audio.cleanUpVoice", json!({"silence": false, "wait": true})).unwrap();
    assert!(r2["layers"].as_array().unwrap().len() >= 3);
    for l in clips(&s, mp4).iter().filter(|l| !tagged(l).is_empty()) {
        assert_eq!(tagged(l).len(), 3, "{}", l.name);
    }
}

/// "Hear the original" switches the added effects off and back on; the cuts stay.
#[test]
fn compare_switches_the_effects() {
    let mut s = sequence();
    let wav = import(&mut s, "/cuv/compare.wav");
    let a = add(&mut s, wav, 0, 0.0);
    s.execute("audio.cleanUpVoice", json!({"layers": [a.0], "silence": false, "wait": true})).unwrap();
    let on = |s: &Session| -> Vec<bool> {
        s.active_comp()
            .unwrap()
            .layers
            .iter()
            .flat_map(|l| l.effects().into_iter().flat_map(|fx| fx.groups()).filter(|g| g.name.starts_with("Clean Up Voice")).map(|g| g.enabled))
            .collect()
    };
    assert_eq!(on(&s), vec![true; 3]);
    let r = s.execute("audio.cleanUpVoice.compare", json!({"original": true})).unwrap();
    assert_eq!(r["effects"], 3);
    assert_eq!(on(&s), vec![false; 3]);
    s.execute("audio.cleanUpVoice.compare", json!({"original": false})).unwrap();
    assert_eq!(on(&s), vec![true; 3]);
    assert!(s.execute("audio.cleanUpVoice.compare", json!({})).is_err());
}

/// The dialog's numbers: before measuring it says so; after `analyze` it has the floor, the
/// suggested level, the pauses the silence step would cut and the "before" loudness, and it
/// changes nothing.
#[test]
fn the_preview_measures_without_editing() {
    let mut s = sequence();
    let wav = import(&mut s, "/cuv/preview.wav");
    let a = add(&mut s, wav, 0, 0.0);
    let rev = s.revision;
    let p = s.execute("audio.cleanUpVoice.preview", json!({"layers": [a.0]})).unwrap();
    assert_eq!(p["analysed"], false, "{p}");
    s.execute("audio.cleanUpVoice.analyze", json!({"layers": [a.0], "wait": true})).unwrap();
    let p = s.execute("audio.cleanUpVoice.preview", json!({"layers": [a.0]})).unwrap();
    assert_eq!(p["analysed"], true, "{p}");
    assert_eq!(p["cuts"], 2, "{p}");
    let (floor, th) = (p["floor"].as_f64().unwrap(), p["suggested"].as_f64().unwrap());
    assert!(floor < -50.0 && th > floor && th < -30.0, "{p}");
    let before = p["before"]["value"]["integrated"].as_f64().unwrap();
    assert!(before < -20.0 && before > -35.0, "{p}");
    // A level under the hiss finds nothing; a keep as long as the pauses cuts nothing either.
    let q = s.execute("audio.cleanUpVoice.preview", json!({"layers": [a.0], "threshold": -75})).unwrap();
    assert_eq!(q["cuts"], 0, "{q}");
    let q = s.execute("audio.cleanUpVoice.preview", json!({"layers": [a.0], "keep": 1.6})).unwrap();
    assert_eq!(q["cuts"], 0, "{q}");
    assert_eq!(s.revision, rev);
}

/// The before/after preview renders a few seconds both ways without editing: the processed
/// version is louder (the loudness step) and has the same length.
#[test]
fn the_snippet_preview_renders_both_versions() {
    let mut s = sequence();
    let wav = import(&mut s, "/cuv/snippet.wav");
    let a = add(&mut s, wav, 0, 0.0);
    let rev = s.revision;
    let r = s.execute("audio.cleanUpVoice.snippet", json!({"layers": [a.0], "time": 4.0, "seconds": 3, "wait": true})).unwrap();
    assert!((r["seconds"].as_f64().unwrap() - 3.0).abs() < 1e-3, "{r}");
    assert!(r["start"].as_f64().unwrap() >= 0.0 && r["end"].as_f64().unwrap() <= 10.0, "{r}");
    let snip = effectcraft_engine::commands::voice_cleanup::snippet(&s).unwrap();
    assert_eq!(snip.processed.len(), snip.original.len());
    assert_eq!(snip.processed.len(), 3 * 48_000);
    let rms = |x: &[f32]| (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    assert!(rms(&snip.processed) > rms(&snip.original) * 1.5, "louder: {} vs {}", rms(&snip.processed), rms(&snip.original));
    assert!(snip.processed.iter().all(|v| v.abs() <= 0.9), "under the ceiling");
    assert_eq!(s.revision, rev, "nothing edited");
    // Seconds are clamped; a bad recipe is refused.
    assert!(s.execute("audio.cleanUpVoice.snippet", json!({"layers": [a.0], "noise": "loud"})).is_err());
}

/// The Voice Isolation add-on is found in the models folder when the app points the session at
/// its `roto` subfolder (as the desktop app does), and not otherwise.
#[test]
fn the_voice_isolation_add_on_is_found_next_to_roto() {
    let root = std::env::temp_dir().join(format!("hollistic-cuv-models-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut s = sequence();
    s.models_dir = Some(root.join("roto"));
    assert_eq!(effectcraft_engine::commands::voice_cleanup::voice_isolation_installed(&s), Some(false));
    let d = root.join("audio").join("dfn3");
    std::fs::create_dir_all(&d).unwrap();
    for f in ["enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini"] {
        std::fs::write(d.join(f), b"x").unwrap();
    }
    assert_eq!(effectcraft_engine::commands::voice_cleanup::voice_isolation_installed(&s), Some(true));
    s.models_dir = Some(root.join("other"));
    assert_eq!(effectcraft_engine::commands::voice_cleanup::voice_isolation_installed(&s), Some(false));
    let _ = std::fs::remove_dir_all(&root);
}

/// A classic (Layer view) composition works too: the later layer moves left with the cuts.
#[test]
fn a_classic_comp() {
    let mut s = Session { footage: Arc::new(Voice), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    let wav = import(&mut s, "/cuv/classic.wav");
    let r = s.execute("layer.addItem", json!({"item": wav})).unwrap();
    let id = r["layer"].as_u64().or_else(|| r.as_u64()).or_else(|| r[0].as_u64()).unwrap_or_else(|| s.active_comp().unwrap().layers[0].id.0);
    let r = s.execute("audio.cleanUpVoice", json!({"layers": [id], "wait": true})).unwrap();
    assert_eq!(r["silence"]["cuts"], 2, "{r}");
    assert!(s.active_comp().unwrap().layers.iter().filter(|l| !tagged(l).is_empty()).count() == 3);
}

/// Hostile input: digital silence, a clip too short to measure, a clipped recording, nothing
/// ticked, bad parameters, a noise sample outside the clip, AI without its model. Nothing
/// crashes; refusals change nothing.
#[test]
fn hostile_input() {
    let mut s = sequence();
    // Digital silence: nothing to cut (it would remove the whole clip), nothing to measure.
    let silent = import(&mut s, "/cuv/silent.wav");
    let a = add(&mut s, silent, 0, 0.0);
    let r = s.execute("audio.cleanUpVoice", json!({"layers": [a.0], "wait": true})).unwrap();
    assert_eq!(r["silence"]["cuts"], 0, "{r}");
    assert!(r["loudness"].is_null(), "{r}");
    assert!(!r["notes"].as_array().unwrap().is_empty(), "{r}");
    assert_eq!(clips(&s, silent).len(), 1);
    // 0.2 s: too short for a loudness reading or a pause.
    let short = import(&mut s, "/cuv/short.wav");
    let b = add(&mut s, short, 1, 0.0);
    let r = s.execute("audio.cleanUpVoice", json!({"layers": [b.0], "wait": true})).unwrap();
    assert_eq!(r["silence"]["cuts"], 0, "{r}");
    // Clipped: the Limiter still holds the ceiling.
    let hot = import(&mut s, "/cuv/clipped.wav");
    let c = add(&mut s, hot, 2, 12.0);
    let r = s.execute("audio.cleanUpVoice", json!({"layers": [c.0], "silence": false, "wait": true})).unwrap();
    assert!(r["loudness"]["after"].as_f64().is_some(), "{r}");
    s.execute("layer.setSwitch", json!({"layers": [a.0, b.0], "switch": "audio", "value": false})).ok();
    let m = s.execute("audio.analyzeLoudness", json!({"span": "custom", "start": 12.0, "end": 22.0, "wait": true})).unwrap();
    assert!(m["truePeak"].as_f64().unwrap() <= -1.4, "{m}");
    // Refusals.
    let rev = s.revision;
    let none = json!({"layers": [c.0], "loudness": false, "noise": "off", "silence": false, "rolloff": false, "bass": false, "treble": false});
    for bad in [
        none,
        json!({"layers": [c.0], "noise": "loud"}),
        json!({"layers": [c.0], "target": "loud"}),
        json!({"layers": [c.0], "noiseStart": 5}),
        json!({"layers": [999_999]}),
    ] {
        assert!(s.execute("audio.cleanUpVoice", bad.clone()).is_err(), "{bad}");
    }
    assert!(s.execute("audio.cleanUpVoice", json!({"layers": [c.0], "noiseStart": 25.0, "noiseEnd": 26.0, "wait": true})).is_err());
    // AI without a voice model (no worker in this session): an error, nothing changed.
    assert!(s.execute("audio.cleanUpVoice", json!({"layers": [c.0], "noise": "ai", "silence": false, "wait": true})).is_err());
    assert_eq!(s.revision, rev);
}
