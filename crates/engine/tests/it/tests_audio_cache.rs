//! The processed-audio cache's session side (`engine/src/audio_cache.rs`): the
//! build job, its status and cancel, the Render Queue's prepare step and strict mix, the
//! measurements and the pins. Every test imports its own footage path: the cache is process-wide.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, Mutex};

use effectcraft_cachestore::{Budget, CacheConfig, Codec, FileStore, Kind};
use effectcraft_effects::audio_rack::RackEffect;
use effectcraft_effects::audio_rack::cached::{TEST_CACHED, TEST_CACHED_FAIL, install_test_effects, test_lowpass};
use effectcraft_project::build::Ids;
use effectcraft_project::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, RenderStatus};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, Project, Value};
use effectcraft_render::audio::processed_audio as pa;
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

const SR: u32 = 48_000;

/// The processed-audio request queue is process-wide and a build takes all of it:
/// the tests that queue or build take turns (this module's and `tests_audio_voice`).
pub(crate) fn pa_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Deterministic noise in −0.4 … 0.4 (L), its negative (R).
struct Noise;

fn noise(j: i64) -> f32 {
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 0.8
}

impl FootageSource for Noise {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        let len = f.duration.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|i| if (0..len).contains(&(j0 + i)) { [noise(j0 + i), -noise(j0 + i)] } else { [0.0, 0.0] }).collect())
    }
}

/// A comp of `secs` with one audio layer of footage `path` ("Voice") carrying the cached test
/// effect (`fail`: its failing twin) at `cutoff`.
fn scene(path: &str, secs: f64, cutoff: f64, fail: bool) -> (Session, ItemId, LayerId) {
    install_test_effects();
    let mut s = Session { footage: Arc::new(Noise), ..Default::default() };
    let cid =
        ItemId(s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 25, "duration": secs})).unwrap()["comp"].as_u64().unwrap());
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; the cache is compared with a plain layer's sound (no clip de-click)
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(secs),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Voice", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let spec = if fail { TEST_CACHED_FAIL.spec() } else { TEST_CACHED.spec() };
    let p = Arc::make_mut(&mut s.project);
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [32.0, 18.0]);
    p.next_id = next;
    g.prop_mut("cutoff").unwrap().value = Value::Scalar(cutoff);
    let l = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap();
    l.name = "Voice".into();
    l.props.sub_mut("effects").unwrap().children.push(g.into());
    s.bump();
    (s, cid, lid)
}

fn mix(s: &Session, cid: ItemId, secs: f64) -> Vec<f32> {
    effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), None, cid, Tick::ZERO, (secs * f64::from(SR)) as usize, SR)
}

fn status(s: &mut Session) -> serde_json::Value {
    s.execute("audio.cacheStatus", json!({"rate": SR})).unwrap()["effects"][0].clone()
}

#[test]
fn the_job_fills_the_cache_and_edits_nothing() {
    let _turn = pa_turn();
    let (mut s, cid, _) = scene("engine-pa-job.wav", 4.0, 200.0, false);
    assert_eq!(status(&mut s)["state"], "pending");
    let dry = mix(&s, cid, 4.0);
    assert!(pa::has_requests(), "the mix asked for its chunk");
    let undo = s.history.undo.len();
    let r = s.execute("audio.buildCache", json!({"wait": true, "rate": SR})).unwrap();
    assert!(r["chunks"].as_u64().unwrap() >= 1, "{r}");
    assert_eq!(s.history.undo.len(), undo, "no undo step");
    let st = status(&mut s);
    assert_eq!((st["state"].as_str(), st["mode"].as_str(), st["progress"].as_f64()), (Some("ready"), Some("source"), Some(1.0)));
    // A headless session (no cache root) mixes it from RAM.
    let wet = mix(&s, cid, 4.0);
    let want = test_lowpass(&dry, SR, 200.0);
    let d = wet.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d <= 1e-6, "{d}");
    // Nothing left to do.
    assert_eq!(s.execute("audio.buildCache", json!({"wait": true, "rate": SR})).unwrap()["chunks"], 0);
}

#[test]
fn cancel_stops_between_chunks_and_keeps_finished_ones() {
    let _turn = pa_turn();
    let (mut s, cid, lid) = scene("engine-pa-cancel.wav", 40.0, 200.0, false);
    let plan = pa::status(&s.project, cid, Some(&[lid]), SR, true).remove(0).plan;
    // This scene's chunks by key: every scene of this module has the same comp, layer and effect
    // ids, and a chunk another test left queued (stale here, but `run` counts it) isn't ours.
    let reqs: Vec<pa::Request> = pa::take_requests().into_iter().filter(|r| r.layer == lid && r.comp == cid && plan.key(r.chunk) == r.key).collect();
    assert_eq!(reqs.len(), 2, "{reqs:?}");
    let keys: Vec<_> = reqs.iter().map(|r| r.key).collect();
    let e = pa::run(&s.project, s.footage.as_ref(), None, reqs, false, &mut |_, done, _| done < 1, &|| false).unwrap_err();
    assert_eq!(e, pa::CANCELLED);
    assert!(pa::present(keys[0]) && !pa::present(keys[1]), "the first chunk stays");
    let st = status(&mut s);
    assert_eq!((st["ready"].as_u64(), st["chunks"].as_u64()), (Some(1), Some(2)));
    // audio.cancelCache drops what is queued.
    pa::status(&s.project, cid, Some(&[lid]), SR, true);
    s.execute("audio.cancelCache", json!({"layers": [lid.0]})).unwrap();
    assert!(pa::take_requests().iter().all(|r| r.layer != lid || r.comp != cid));
}

#[test]
fn a_failing_effect_reports_failed_with_its_message() {
    let _turn = pa_turn();
    let (mut s, _, lid) = scene("engine-pa-failing.wav", 4.0, 200.0, true);
    let e = s.execute("audio.buildCache", json!({"layers": [lid.0], "wait": true, "rate": SR})).unwrap_err().to_string();
    assert!(e.contains(effectcraft_effects::audio_rack::cached::TEST_FAIL_MESSAGE), "{e}");
    let st = status(&mut s);
    assert_eq!(st["state"], "failed");
    assert_eq!(st["why"], effectcraft_effects::audio_rack::cached::TEST_FAIL_MESSAGE);
    // Not requested again by a mix (no retry loop).
    let cid = s.active_comp_id().unwrap();
    mix(&s, cid, 1.0);
    assert!(pa::take_requests().iter().all(|r| r.layer != lid || r.comp != cid));
}

#[test]
fn analyze_loudness_measures_the_processed_level() {
    let _turn = pa_turn();
    let (mut s, cid, _) = scene("engine-pa-loudness.wav", 4.0, 60.0, false);
    let r = s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "comp"})).unwrap();
    let processed = r["integrated"].as_f64().unwrap();
    // The same layer without the effect.
    let p = Arc::make_mut(&mut s.project);
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.clear();
    s.bump();
    let dry = s.execute("audio.analyzeLoudness", json!({"wait": true, "span": "comp"})).unwrap()["integrated"].as_f64().unwrap();
    assert!(processed < dry - 10.0, "a 60 Hz low-pass on noise is much quieter: {processed} vs {dry}");
}

/// Mixes each export's audio as the writers do (one-second blocks, under the strict scope) and
/// records a hash of the samples.
struct Mixing(Arc<Mutex<Vec<u64>>>);

impl Exporter for Mixing {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> std::result::Result<ExportResult, String> {
        // As `export::wants_audio`: WAV / AIFF always, a movie unless Audio Output
        // is Off, an image sequence never.
        let om = &job.item.output;
        if !(om.format.is_audio_only() || (om.format.is_movie() && om.audio != AudioOutput::Off)) {
            return Ok(ExportResult { path: job.path.to_string(), frames: 1, ..Default::default() });
        }
        // The project as the item's Render Settings render it (as the export's `Cx::new`).
        let mut project = job.project.clone();
        render_settings(&mut project, &job.item.settings);
        let comp = project.comp(job.item.comp).ok_or("no comp")?;
        let (a, b) = job.item.settings.span(comp);
        let (first, last) = (a.to_units_floor(i64::from(SR)), b.to_units_floor(i64::from(SR)));
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut i = first;
        while i < last {
            let n = (last - i).min(i64::from(SR));
            let buf = {
                let _strict = pa::strict();
                effectcraft_render::audio::mix_comp(&project, job.footage, job.expr, job.item.comp, Tick::from_units(i, i64::from(SR)), n as usize, SR)
            };
            for v in buf {
                h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
            }
            i += n;
            if !progress((i - first) as u64, (last - first) as u64) {
                return Err(effectcraft_engine::render_queue::CANCELLED.into());
            }
        }
        self.0.lock().unwrap().push(h);
        Ok(ExportResult { path: job.path.to_string(), frames: 1, ..Default::default() })
    }
    /// Counted ([`HOOKED`]): the prepare asks once per distinct override set.
    fn apply_render_settings(&self, project: &mut Project, settings: &RenderSettings) {
        HOOKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        render_settings(project, settings);
    }
}

/// How many times [`Mixing`]'s `apply_render_settings` ran (under [`pa_turn`]).
static HOOKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The export's Effects and Solo Switches overrides (`export::apply_render_settings`,
/// which this test binary can't reach): Effects All On / All Off, Solo Switches All Off (a
/// sequence's soloed tracks too, the sync run again).
fn render_settings(p: &mut Project, s: &RenderSettings) {
    use effectcraft_project::render_queue::{CurrentOrOff, EffectsMode};
    let ids: Vec<ItemId> = p.comps().map(|(i, _)| *i).collect();
    for id in ids {
        let Some(c) = p.comp_mut(id) else { continue };
        for l in c.layers.iter_mut() {
            match s.effects {
                EffectsMode::Current => {}
                EffectsMode::AllOn => l.switches.effects = true,
                EffectsMode::AllOff => l.switches.effects = false,
            }
            l.switches.solo &= s.solo != CurrentOrOff::AllOff;
        }
        if let Some(e) = c.edit.as_mut().filter(|_| s.solo == CurrentOrOff::AllOff) {
            e.video_tracks.iter_mut().chain(&mut e.audio_tracks).for_each(|t| t.solo = false);
            effectcraft_project::edit_sequence::sync_comp(c);
        }
    }
}

#[test]
fn an_export_with_chunks_missing_equals_one_after_a_build() {
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, _, _) = scene("engine-pa-export.wav", 3.0, 200.0, false);
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    let failures = effectcraft_render::ai::failures();
    for n in 0..2 {
        s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out(&format!("pa1390/out{n}.wav"))})).unwrap();
    }
    s.execute("renderQueue.render", json!({})).unwrap();
    for it in &s.project.render_queue {
        assert!(matches!(it.status, RenderStatus::Done), "{:?}", it.status);
    }
    assert_eq!(effectcraft_render::ai::failures(), failures, "nothing missed under the strict scope");
    let got = hashes.lock().unwrap().clone();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0], got[1], "missing at the start or built: the same samples");
    assert_eq!(status(&mut s)["state"], "ready");
}

#[test]
fn a_failing_effect_stops_the_export_naming_it() {
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, _, _) = scene("engine-pa-export-fail.wav", 3.0, 200.0, true);
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa1390/fail.wav")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    match &s.project.render_queue[0].status {
        RenderStatus::Failed(e) => assert!(e.contains("Test Cached Fail on Voice"), "{e}"),
        other => panic!("{other:?}"),
    }
    assert!(hashes.lock().unwrap().is_empty(), "no samples were written");
}

#[test]
fn a_preview_mix_with_chunks_missing_counts_no_failure() {
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (s, cid, _) = scene("engine-pa-preview.wav", 2.0, 200.0, false);
    let before = effectcraft_render::ai::failures();
    mix(&s, cid, 2.0);
    assert_eq!(effectcraft_render::ai::failures(), before);
}

#[test]
fn the_pins_keep_the_projects_chunks_from_eviction() {
    let _turn = pa_turn();
    let (mut s, cid, lid) = scene("engine-pa-pins.wav", 40.0, 200.0, false);
    let keys = pa::keys_in_use(&s.project, &[SR]);
    assert_eq!(keys.len(), 2, "two chunks of the 40 s layer");
    assert_eq!(effectcraft_engine::audio_cache::pin_rates(&s), vec![SR]);
    // A queued item at 44.1 kHz pins its chunks too.
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa1390/pins.wav")})).unwrap();
    s.execute("renderQueue.setOutputModule", json!({"item": s.project.render_queue[0].id, "sampleRate": 44100})).unwrap();
    let rates = effectcraft_engine::audio_cache::pin_rates(&s);
    assert_eq!(rates, vec![44_100, SR]);
    assert_eq!(pa::keys_in_use(&s.project, &rates).len(), 4);
    let dir = std::env::temp_dir().join(format!("ec-pa-pins-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = FileStore::open(&dir, Kind::ProcessedAudio).unwrap();
    store.wait_indexed();
    let other = effectcraft_cachestore::Key(0x1390);
    for k in keys.iter().chain([&other]) {
        store.put(*k, Codec::RAW, &[7u8; 4096]);
    }
    let pins = pa::pin_in(&store, &keys);
    effectcraft_cachestore::enforce(&[&store], &Budget::new(0, &CacheConfig::default()), 0);
    assert!(keys.iter().all(|k| store.contains(*k)), "pinned chunks stay");
    assert!(!store.contains(other), "an unpinned entry is evicted");
    drop(pins);
    let _ = (cid, lid);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Backwards after a cached effect: the mix hands the effect the layer's
/// sound mirrored, so its chunks are built from the mirrored input too (they were built from the
/// forward sound: the layer played its processed sound forwards), and turning Backwards on or off
/// moves the chunks' keys.
#[test]
fn a_backwards_effect_after_a_cached_one_plays_the_processed_sound_backwards() {
    let _turn = pa_turn();
    let (mut s, cid, lid) = scene("engine-pa-backwards.wav", 4.0, 200.0, false);
    // Keyed cutoff (the same value twice): Layer mode, whose key is the chain before the effect.
    for t in [0.0, 1.0] {
        s.execute("prop.addKey", json!({"layer": lid.0, "path": "effects/#1/cutoff", "time": t, "value": 200.0})).unwrap();
    }
    let key = |s: &Session| {
        let st = pa::status(&s.project, cid, Some(&[lid]), SR, false).remove(0);
        assert_eq!(st.plan.mode, pa::Mode::Layer);
        st.plan.key(0)
    };
    let forwards = key(&s);
    s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": "ec.audio.backwards"})).unwrap();
    assert_ne!(key(&s), forwards, "Backwards after the effect moves its key");
    // With the chunk missing the mix plays the dry input: the layer's sound mirrored.
    let dry = mix(&s, cid, 4.0);
    s.execute("audio.buildCache", json!({"layers": [lid.0], "wait": true, "rate": SR})).unwrap();
    let wet = mix(&s, cid, 4.0);
    let want = test_lowpass(&dry, SR, 200.0);
    let edge = (SR as usize / 20) * 2; // the layer's de-click at both ends
    let d = wet[edge..wet.len() - edge].iter().zip(&want[edge..want.len() - edge]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d <= 1e-5, "the processed sound of the mirrored input: {d}");
}

/// The prepare step's rate and audio rule are the export's for every format
/// (`export::loudness::written_format`: Opus's 48 kHz for WebM, else the module's rate clamped
/// to 8-192 kHz; `export::wants_audio`: WAV / AIFF always, a movie unless Off, others never).
#[test]
fn the_prepare_rate_and_audio_rule_are_the_exports_for_every_format() {
    use effectcraft_engine::audio_cache::{writes_audio, written_audio_rate};
    for f in OutputFormat::ALL {
        let movie =
            matches!(f, OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 | OutputFormat::ProRes | OutputFormat::Uncompressed | OutputFormat::WebM);
        let sound_file = matches!(f, OutputFormat::Wav | OutputFormat::Aiff);
        for (rate, want) in [(44_100, 44_100), (4_000, 8_000), (400_000, 192_000)] {
            let om = OutputModule { format: f, audio_sample_rate: rate, ..Default::default() };
            assert_eq!(written_audio_rate(&om), if f == OutputFormat::WebM { 48_000 } else { want }, "{f:?} at {rate}");
        }
        for a in [AudioOutput::Auto, AudioOutput::On, AudioOutput::Off] {
            let om = OutputModule { format: f, audio: a, ..Default::default() };
            assert_eq!(writes_audio(&om), sound_file || (movie && a != AudioOutput::Off), "{f:?} {a:?}");
        }
    }
}

/// A WebM module keeps the 44.1 kHz it had as H.264 (the panel hides the rate for
/// WebM), but its export mixes at 48 kHz: the queue prepared 44.1 kHz chunks and the export
/// stopped on a strict miss. Now it prepares (and pins) the 48 kHz ones.
#[test]
fn a_webm_item_set_to_44_1_khz_prepares_the_48_khz_chunks_its_export_mixes() {
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, _, _) = scene("engine-pa-webm.wav", 3.0, 200.0, false);
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "h264", "output": effectcraft_engine::test_support::tmp_out("pa2340/webm.mp4")})).unwrap();
    let id = s.project.render_queue[0].id;
    s.execute("renderQueue.setOutputModule", json!({"item": id, "sampleRate": 44100})).unwrap();
    s.execute("renderQueue.setOutputModule", json!({"item": id, "format": "webm"})).unwrap();
    let om = &s.project.render_queue[0].output;
    assert_eq!((om.format, om.audio_sample_rate), (OutputFormat::WebM, 44_100), "switching to WebM keeps the module's rate");
    assert_eq!(effectcraft_engine::audio_cache::pin_rates(&s), vec![SR], "pinned at the rate the export mixes at");
    let failures = effectcraft_render::ai::failures();
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert_eq!(effectcraft_render::ai::failures(), failures, "nothing missed under the strict scope: {}", effectcraft_render::ai::last_failure());
    assert_eq!(hashes.lock().unwrap().len(), 1);
    let keys = pa::keys_in_use(&s.project, &[48_000]);
    assert!(!keys.is_empty() && keys.iter().all(|k| pa::present(*k)), "the 48 kHz chunks were built");
}

/// A module that writes no sound prepares none: a PNG sequence of a layer whose
/// cached effect fails rendered nothing ("Test Cached Fail on Voice: …"), though it writes no
/// sound. A WAV with Audio Output Off still writes its sound (the file is the sound), so it
/// prepares it: it skipped the prepare and its export missed.
#[test]
fn a_module_prepares_audio_only_when_it_writes_sound() {
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, _, _) = scene("engine-pa-png.wav", 2.0, 200.0, true);
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "png", "output": effectcraft_engine::test_support::tmp_out("pa2340/png/frame_[#####].png")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert!(hashes.lock().unwrap().is_empty(), "no sound mixed");

    let (mut s, _, _) = scene("engine-pa-wav-off.wav", 2.0, 200.0, false);
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "wav", "audio": "off", "output": effectcraft_engine::test_support::tmp_out("pa2340/off.wav")})).unwrap();
    assert_eq!(s.project.render_queue[0].output.audio, AudioOutput::Off);
    let failures = effectcraft_render::ai::failures();
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert_eq!(effectcraft_render::ai::failures(), failures, "nothing missed under the strict scope: {}", effectcraft_render::ai::last_failure());
    assert_eq!(hashes.lock().unwrap().len(), 1, "the WAV's sound was mixed");
}

/// The pins keep the chunks of every output module that writes sound: a PNG
/// sequence item with a WAV module added (Add Output Module) at 44.1 kHz renders, and prepares,
/// that module's 44.1 kHz chunks; the pins kept only the first module's rate.
#[test]
fn the_pins_keep_the_rate_of_every_output_module() {
    let _turn = pa_turn();
    let (mut s, _, _) = scene("engine-pa-extra.wav", 1.0, 200.0, false);
    s.execute("renderQueue.add", json!({"format": "png", "output": effectcraft_engine::test_support::tmp_out("pa2340/extra/frame_[#####].png")})).unwrap();
    let wav = OutputModule { format: OutputFormat::Wav, audio_sample_rate: 44_100, ..OutputModule::for_format(OutputFormat::Wav) };
    Arc::make_mut(&mut s.project).render_queue[0].extra_outputs.push(wav);
    assert_eq!(effectcraft_engine::audio_cache::pin_rates(&s), vec![44_100, SR]);
}

/// Renders the item's queue entry with `exporter` and checks it finished with no
/// strict miss (every chunk its overridden mix heard was prepared).
fn render_without_a_miss(s: &mut Session) {
    let failures = effectcraft_render::ai::failures();
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert_eq!(effectcraft_render::ai::failures(), failures, "nothing missed under the strict scope: {}", effectcraft_render::ai::last_failure());
}

/// Render Settings ▸ Effects ▸ All On turns on a layer's Effects switch that is off
/// in the project, so the export hears its cached effect; the prepare read the saved project,
/// skipped the layer and the export missed its chunks ("processed audio … isn't ready").
#[test]
fn effects_all_on_prepares_a_layer_whose_effects_switch_is_off() {
    use effectcraft_project::render_queue::EffectsMode;
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, cid, lid) = scene("engine-pa-all-on.wav", 3.0, 200.0, false);
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(lid).unwrap().switches.effects = false;
    s.bump();
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa2344/all-on.wav")})).unwrap();
    Arc::make_mut(&mut s.project).render_queue[0].settings.effects = EffectsMode::AllOn;
    render_without_a_miss(&mut s);
    assert_eq!(hashes.lock().unwrap().len(), 1);
    let mut on = (*s.project).clone();
    render_settings(&mut on, &s.project.render_queue[0].settings);
    let keys = pa::keys_in_use(&on, &[SR]);
    assert!(!keys.is_empty() && keys.iter().all(|k| pa::present(*k)), "the layer's chunks were built");
}

/// The pins keep the chunks a queued Effects ▸ All On item's prepare builds (the
/// layer's Effects switch off in the project): they read the saved project, so a cache-budget
/// pass between the prepare and the item's read could evict them. Without the item they go.
#[test]
fn the_pins_keep_the_chunks_an_effects_all_on_item_hears() {
    use effectcraft_project::render_queue::EffectsMode;
    let _turn = pa_turn();
    let (mut s, cid, lid) = scene("engine-pa-pins-all-on.wav", 3.0, 200.0, false);
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(lid).unwrap().switches.effects = false;
    s.bump();
    s.exporter = Some(Arc::new(Mixing(Arc::new(Mutex::new(vec![])))));
    assert!(effectcraft_engine::audio_cache::pin_keys(&s).is_empty(), "the switch is off: nothing heard");
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa2694/pins-all-on.wav")})).unwrap();
    Arc::make_mut(&mut s.project).render_queue[0].settings.effects = EffectsMode::AllOn;
    s.bump();
    let mut on = (*s.project).clone();
    render_settings(&mut on, &s.project.render_queue[0].settings);
    let heard = pa::keys_in_use(&on, &effectcraft_engine::audio_cache::pin_rates(&s));
    assert!(!heard.is_empty());
    let pinned = effectcraft_engine::audio_cache::pin_keys(&s);
    assert!(heard.iter().all(|k| pinned.contains(k)), "the All On item's chunks are pinned: {heard:?} vs {pinned:?}");
    // Unchecked (not rendered): not pinned.
    Arc::make_mut(&mut s.project).render_queue[0].render = false;
    s.bump();
    assert!(effectcraft_engine::audio_cache::pin_keys(&s).is_empty(), "an unqueued item pins nothing");
    Arc::make_mut(&mut s.project).render_queue[0].render = true;
    Arc::make_mut(&mut s.project).render_queue.clear();
    s.bump();
    assert!(effectcraft_engine::audio_cache::pin_keys(&s).is_empty(), "without the item they aren't");
}

/// Solo Switches ▸ All Off over a sequence whose A2 track is soloed: the sync
/// holds the A1 clip's Audio switch off in the project, the export gives it back and hears its
/// cached effect; the prepare skipped the clip and the export missed its chunks.
#[test]
fn solo_all_off_prepares_the_clip_a_soloed_track_silences() {
    use effectcraft_project::edit_sequence::{ClipMeta, EditLayout, Track, sync_comp};
    use effectcraft_project::render_queue::CurrentOrOff;
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, cid, voice) = scene("engine-pa-solo-off.wav", 3.0, 200.0, false);
    // A second clip with no cached effect, on A2.
    let f = Footage {
        path: "engine-pa-solo-off-other.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(3.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Other", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let other = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let c = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap();
    let mut edit = EditLayout { audio_tracks: vec![Track::new("A1"), Track::new("A2")], ..EditLayout::default() };
    edit.audio_tracks[1].solo = true;
    c.edit = Some(edit);
    for (lid, lane) in [(voice, 0), (other, 1)] {
        c.layer_mut(lid).unwrap().clip = Some(ClipMeta { audio: Some(lane), ..ClipMeta::default() });
    }
    sync_comp(c);
    s.bump();
    let l = s.project.comp(cid).unwrap().layer(voice).unwrap();
    assert!(!effectcraft_render::audio::audible(&s.project, l), "A2's solo silences the A1 clip in the project");
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Mixing(hashes.clone())));
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa2344/solo-off.wav")})).unwrap();
    Arc::make_mut(&mut s.project).render_queue[0].settings.solo = CurrentOrOff::AllOff;
    render_without_a_miss(&mut s);
    assert_eq!(hashes.lock().unwrap().len(), 1);
    let mut off = (*s.project).clone();
    render_settings(&mut off, &s.project.render_queue[0].settings);
    let keys = pa::keys_in_use(&off, &[SR]);
    assert!(!keys.is_empty() && keys.iter().all(|k| pa::present(*k)), "the A1 clip's chunks were built");
}

/// The prepare copies the project once per distinct override set (an Effects
/// ▸ All On item's two output modules share one copy) and not at all for an item without one.
#[test]
fn the_prepare_copies_the_project_once_per_override_set() {
    use effectcraft_project::render_queue::EffectsMode;
    use std::sync::atomic::Ordering;
    let _turn = pa_turn();
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let (mut s, _, _) = scene("engine-pa-copies.wav", 1.0, 200.0, false);
    s.exporter = Some(Arc::new(Mixing(Arc::new(Mutex::new(vec![])))));
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa2344/copies-plain.wav")})).unwrap();
    let before = HOOKED.load(Ordering::Relaxed);
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert_eq!(HOOKED.load(Ordering::Relaxed), before, "no override: the saved project, no copy");
    s.execute("renderQueue.add", json!({"format": "wav", "output": effectcraft_engine::test_support::tmp_out("pa2344/copies-on.wav")})).unwrap();
    let item = &mut Arc::make_mut(&mut s.project).render_queue[1];
    item.settings.effects = EffectsMode::AllOn;
    item.extra_outputs.push(OutputModule { format: OutputFormat::Wav, audio_sample_rate: 44_100, ..OutputModule::for_format(OutputFormat::Wav) });
    s.execute("renderQueue.render", json!({})).unwrap();
    assert!(matches!(s.project.render_queue[1].status, RenderStatus::Done), "{:?}", s.project.render_queue[1].status);
    assert_eq!(HOOKED.load(Ordering::Relaxed), before + 1, "one copy for the item's two modules");
}
