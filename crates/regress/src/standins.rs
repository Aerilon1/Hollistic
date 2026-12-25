//! Deterministic CPU stand-ins for every AI slot, so the CPU tier tests the
//! custom plumbing (commands, caches, retime mapping, scaling, caption placement, export) on the
//! real command and render path without the ML worker, the runtime or any model.
//!
//! | slot | stand-in |
//! |---|---|
//! | `render::ai::set_interpolator` | [`CrossFade`]: `a × (1 − t) + b × t` |
//! | `render::ai::set_processor` | [`Bilinear`]: Upscale steps bilinear 2× / 4×; Restore and Depth leave the pixels |
//! | `render::ai::set_analyser` | [`MeanDiff`]: cut scores and motion from mean frame differences |
//! | `effects::ai_matte::set_matter` | [`PaletteMatte`]: the generator's foreground (its alpha) |
//! | `effects::ai_detect::set_detector` | [`ForegroundBox`]: one box around the foreground |
//! | `effects::ai_filters::set_restorer` | [`Unchanged`]: the frame as it is; AI Upscale's `upscale` bilinear 2× / 4× |
//! | `captions::speech::install` | [`ScriptedWords`]: the workflow's scripted words; with `voices`, [`ScriptedRecognizer`]: each piece's voiced runs, named after the `synth_voice` take whose script they line up with |
//! | `effects::roto::set_model` | none (Roto Brush runs its classic engine) |
//! | `effects::audio_rack::cached::set_separator` | [`HalfVoice`]: half of the input is the "voice"; records each request's rate |
//! | `render::cutout_model::set_model` | [`PaletteCutout`]: Remove Background's masks are the generator's foreground on each frame (a click's and every propagated frame's) |
//!
//! The slots are process-wide, so a workflow holds [`Installed`] for its whole run: it takes a
//! process-wide turn (a mutex, as the engine's depth tests do with `TURN`), installs the stand-ins
//! and removes them all when dropped.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use effectcraft_captions::speech::{RSegment, RWord, Recognised, Recognizer, Request};
use effectcraft_effects::ai_detect::Obj;
use effectcraft_project::FrameProcess;
use effectcraft_raster::Image;
use serde_json::Value;

use crate::media::{ANIMATION_FG_COLOURS, ANIMATION_PALETTE};

/// Fingerprints of the stand-ins (any fixed values: they only have to differ from 0).
const FP: u64 = 0x5245_4752_4553_5300;

static TURN: Mutex<()> = Mutex::new(());

/// The process-wide turn of the AI slots: one workflow (or test) at a time.
pub fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the stand-ins saw, for structure checks.
#[derive(Debug, Default)]
pub struct Recording {
    pub interpolations: Mutex<u64>,
    pub processed: Mutex<u64>,
    pub recognised: Mutex<Vec<Request>>,
    /// How many spans each `speaker_embed` call was asked for.
    pub embedded: Mutex<Vec<usize>>,
    /// The rate of every voice separation.
    pub separated: Mutex<Vec<u32>>,
}

impl Recording {
    /// The recording as JSON (`$standins.interpolations` in a workflow).
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "interpolations": *self.interpolations.lock().unwrap_or_else(PoisonError::into_inner),
            "processed": *self.processed.lock().unwrap_or_else(PoisonError::into_inner),
            "embedded": self.embedded.lock().unwrap_or_else(PoisonError::into_inner).clone(),
            "separated": self.separated.lock().unwrap_or_else(PoisonError::into_inner).clone(),
            "recognised": self.recognised.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|r| serde_json::json!({"model": r.model, "language": r.language, "align": r.align})).collect::<Vec<_>>(),
        })
    }
}

fn bump(m: &Mutex<u64>) {
    *m.lock().unwrap_or_else(PoisonError::into_inner) += 1;
}

/// A workflow's stand-in settings (its `standins` object): the scripted words and their language.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    pub words: Vec<RWord>,
    pub language: String,
    /// `voices`: the `synth_voice` media (their `as` names) the recogniser hears.
    pub voices: Vec<String>,
    /// Their scripts (the workflow fills them in from the media parameters): with
    /// any, the recogniser is [`ScriptedRecognizer`] instead of the fixed `words`.
    pub scripts: Vec<Vec<RWord>>,
}

impl Config {
    /// `{"words": [{"text", "start", "end"}…], "language"?: "en", "voices"?: [media name…]}`.
    pub fn from_json(v: Option<&Value>) -> Result<Config, String> {
        let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(Config { language: "en".into(), ..Default::default() }) };
        let o = v.as_object().ok_or("standins: an object")?;
        let mut words = vec![];
        for w in o.get("words").and_then(Value::as_array).into_iter().flatten() {
            let text = w.get("text").and_then(Value::as_str).ok_or("standins.words: each needs `text`")?;
            let start = w.get("start").and_then(Value::as_f64).ok_or("standins.words: each needs `start` (s)")?;
            let end = w.get("end").and_then(Value::as_f64).ok_or("standins.words: each needs `end` (s)")?;
            words.push(RWord { text: text.into(), start, end, conf: 1.0 });
        }
        let language = o.get("language").and_then(Value::as_str).unwrap_or("en").to_string();
        let voices: Vec<String> = match o.get("voices") {
            None | Some(Value::Null) => vec![],
            Some(Value::Array(a)) => a.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<_>>().ok_or("standins.voices: media names")?,
            Some(_) => return Err("standins.voices: a list of `synth_voice` media names".into()),
        };
        if !voices.is_empty() && !words.is_empty() {
            return Err("standins: `words` or `voices`, not both".into());
        }
        Ok(Config { words, language, voices, scripts: vec![] })
    }
}

/// The stand-ins, installed while this lives (with the turn held).
pub struct Installed {
    pub record: Arc<Recording>,
    _turn: MutexGuard<'static, ()>,
}

/// Take the turn and install every stand-in.
pub fn install(cfg: &Config) -> Installed {
    let turn = turn();
    let record = Arc::new(Recording::default());
    effectcraft_render::ai::set_interpolator(Some(Arc::new(CrossFade { record: record.clone() })));
    effectcraft_render::ai::set_processor(Some(Arc::new(Bilinear { record: record.clone() })));
    effectcraft_render::ai::set_analyser(Some(Arc::new(MeanDiff)));
    effectcraft_effects::ai_matte::set_matter(Some(Arc::new(PaletteMatte)));
    effectcraft_effects::ai_detect::set_detector(Some(Arc::new(ForegroundBox)));
    effectcraft_effects::ai_filters::set_restorer(Some(Arc::new(Unchanged)));
    effectcraft_captions::speech::install(Some(Arc::new(ScriptedWords { cfg: cfg.clone(), record: record.clone() })));
    effectcraft_effects::roto::set_model(None);
    effectcraft_effects::audio_rack::cached::set_separator(Some(Arc::new(HalfVoice { record: record.clone() })));
    effectcraft_render::cutout_model::set_model(Some(Arc::new(PaletteCutout)));
    Installed { record, _turn: turn }
}

/// Empty every AI slot.
pub fn uninstall() {
    effectcraft_render::ai::set_interpolator(None);
    effectcraft_render::ai::set_processor(None);
    effectcraft_render::ai::set_analyser(None);
    effectcraft_effects::ai_matte::set_matter(None);
    effectcraft_effects::ai_detect::set_detector(None);
    effectcraft_effects::ai_filters::set_restorer(None);
    effectcraft_captions::speech::install(None);
    effectcraft_effects::roto::set_model(None);
    effectcraft_effects::audio_rack::cached::set_separator(None);
    effectcraft_render::cutout_model::set_model(None);
}

impl Drop for Installed {
    fn drop(&mut self) {
        uninstall();
    }
}

// ---------------------------------------------------------------- voice separation

/// The voice separator: half of the input is the voice, so Voice Isolation's cache, mix and
/// export plumbing is checked exactly (the real separation is the GPU tier's).
pub struct HalfVoice {
    record: Arc<Recording>,
}

/// What [`HalfVoice`] gives for `audio`.
pub const HALF_VOICE: f32 = 0.5;

impl effectcraft_effects::audio_rack::cached::Separator for HalfVoice {
    fn separate(&self, req: &effectcraft_effects::audio_rack::cached::SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        self.record.separated.lock().unwrap_or_else(PoisonError::into_inner).push(req.rate);
        Ok(req.audio.iter().map(|v| v * HALF_VOICE).collect())
    }
}

// ---------------------------------------------------------------- frames

/// The interpolator: a plain cross-fade, so in-betweens are exact and predictable.
pub struct CrossFade {
    record: Arc<Recording>,
}

/// `a × (1 − t) + b × t` (sizes must match; `None` otherwise).
pub fn cross_fade(a: &Image, b: &Image, t: f32) -> Option<Image> {
    if (a.width, a.height) != (b.width, b.height) {
        return None;
    }
    let t = t.clamp(0.0, 1.0);
    let data = a.data.iter().zip(&b.data).map(|(p, q)| [0, 1, 2, 3].map(|c| p[c] * (1.0 - t) + q[c] * t)).collect();
    Some(Image { width: a.width, height: a.height, data })
}

impl effectcraft_render::ai::FrameInterpolator for CrossFade {
    fn fingerprint(&self) -> u64 {
        FP | 1
    }
    fn interpolate(&self, _pair: u64, a: &Image, b: &Image, t: f32) -> Option<Image> {
        bump(&self.record.interpolations);
        cross_fade(a, b, t)
    }
}

/// Bilinear resampling to `w × h` (pixel centres at +0.5, clamped to the edge).
pub fn bilinear(img: &Image, w: u32, h: u32) -> Image {
    let mut out = Image::new(w, h);
    if img.is_empty() || w == 0 || h == 0 {
        return out;
    }
    let (kx, ky) = (img.width as f32 / w as f32, img.height as f32 / h as f32);
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * ky - 0.5).max(0.0);
        let (y0, ty) = (fy.floor() as i64, fy.fract());
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * kx - 0.5).max(0.0);
            let (x0, tx) = (fx.floor() as i64, fx.fract());
            let (a, b) = (img.get_clamped(x0, y0), img.get_clamped(x0 + 1, y0));
            let (c, d) = (img.get_clamped(x0, y0 + 1), img.get_clamped(x0 + 1, y0 + 1));
            let px = [0, 1, 2, 3].map(|k| (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty);
            let i = out.idx(x, y);
            if let Some(o) = out.data.get_mut(i) {
                *o = px;
            }
        }
    }
    out
}

/// The footage processor (Interpret Footage ▸ AI Processing, `comp.upscale {ai: true}`).
pub struct Bilinear {
    record: Arc<Recording>,
}

impl effectcraft_render::ai::FrameProcessor for Bilinear {
    fn fingerprint(&self) -> u64 {
        FP | 2
    }
    fn process(&self, _frame: u64, chain: &[FrameProcess], img: &Image) -> Option<Image> {
        bump(&self.record.processed);
        let mut cur = img.clone();
        for step in chain {
            if let FrameProcess::Upscale { factor, .. } = step {
                let f = u32::from(*factor).clamp(1, 8);
                cur = bilinear(&cur, cur.width.saturating_mul(f), cur.height.saturating_mul(f));
            }
        }
        Some(cur)
    }
}

fn mean_abs_diff(a: &Image, b: &Image) -> f32 {
    let n = a.data.len().min(b.data.len()).max(1);
    a.data.iter().zip(&b.data).map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f32>() / 3.0).sum::<f32>() / n as f32
}

/// The frame analyser: a pair's cut score is its mean difference (×4, clamped to 1); a frame's
/// "flow" is its mean difference from the reference ×255.
pub struct MeanDiff;

impl effectcraft_render::ai::FrameAnalyser for MeanDiff {
    fn cut_scores(&self, _model: Option<&str>, frames: &[Image], progress: &dyn Fn(usize, usize) -> bool) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(frames.len().saturating_sub(1));
        for (i, w) in frames.windows(2).enumerate() {
            if !progress(i, frames.len().saturating_sub(1)) {
                return Err("cancelled".into());
            }
            out.push((mean_abs_diff(&w[0], &w[1]) * 4.0).min(1.0));
        }
        Ok(out)
    }
    fn motion_dedup(&self, _model: Option<&str>, frames: &[Image], threshold: f32) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (mut keep, mut flow) = (vec![], vec![0.0]);
        let mut reference = 0;
        for i in 1..frames.len() {
            let (Some(r), Some(f)) = (frames.get(reference), frames.get(i)) else { break };
            let v = mean_abs_diff(r, f) * 255.0;
            flow.push(v);
            if v >= threshold {
                keep.push(i);
                reference = i;
            }
        }
        Ok((keep, flow))
    }
}

// ---------------------------------------------------------------- planes

/// The palette plane of a premultiplied pixel: `Some(true)` for the generator's foreground
/// (the character), `Some(false)` for its background, `None` off the palette (another clip, the
/// barcode, a blend).
pub fn palette_plane(px: &[f32; 4]) -> Option<bool> {
    let a = px[3];
    if a < 0.5 {
        return Some(false);
    }
    let rgb = [px[0] / a, px[1] / a, px[2] / a];
    ANIMATION_PALETTE.iter().position(|c| (0..3).all(|k| (rgb[k] - c[k] as f32 / 255.0).abs() <= 1.5 / 255.0)).map(|i| i < ANIMATION_FG_COLOURS)
}

/// The matter: 1 on the generator's foreground colours, 0 elsewhere.
pub struct PaletteMatte;

impl effectcraft_effects::ai_matte::Matter for PaletteMatte {
    fn fingerprint(&self) -> u64 {
        FP | 4
    }
    fn matte(&self, _model: &str, frames: &[&Image]) -> Option<Vec<effectcraft_effects::ai_matte::Matte>> {
        Some(
            frames
                .iter()
                .map(|f| effectcraft_effects::ai_matte::Matte {
                    width: f.width,
                    height: f.height,
                    data: f.data.iter().map(|p| if palette_plane(p) == Some(true) { 1.0 } else { 0.0 }).collect(),
                })
                .collect(),
        )
    }
}

/// Remove Background's stand-in model: a mask is the generator's foreground (its alpha)
/// on the frame it is for, at the decoder's size (1024 long side). The embedding is the frame's
/// foreground plane; a propagated frame reads its own pixels (the scripted motion moved the
/// character there), so the CPU tier tests the store, the passes, the pre-stage and the export.
pub struct PaletteCutout;

/// The decoder's mask size for a `w × h` frame (1024 long side).
pub fn cutout_mask_size(w: u32, h: u32) -> (usize, usize) {
    let (wf, hf) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let k = 1024.0 / wf.max(hf);
    (((wf * k).round() as usize).max(1), ((hf * k).round() as usize).max(1))
}

/// The foreground of a `w × h` plane (row-major, 1 = foreground) as a mask of size `(mw, mh)`.
fn plane_mask(fg: &[f32], (w, h): (usize, usize), (mw, mh): (usize, usize)) -> effectcraft_effects::autocutout::Mask {
    let matte = (0..mw * mh)
        .map(|i| {
            // Each mask pixel's centre.
            let (x, y) = ((2 * (i % mw) + 1) * w / (2 * mw.max(1)), (2 * (i / mw) + 1) * h / (2 * mh.max(1)));
            if fg.get(y * w + x).copied().unwrap_or(0.0) >= 0.5 { 255 } else { 0 }
        })
        .collect();
    effectcraft_effects::autocutout::Mask { w: mw, h: mh, matte, ..Default::default() }
}

fn fg_plane(img: &Image) -> Vec<f32> {
    img.data.iter().map(|p| if palette_plane(p) == Some(true) { 1.0 } else { 0.0 }).collect()
}

impl effectcraft_render::cutout_model::CutoutModel for PaletteCutout {
    fn embed(&self, _: &str, frame: &Image, _: u64, _: bool) -> Result<effectcraft_render::cutout_store::Embedding, String> {
        Ok(effectcraft_render::cutout_store::Embedding { top: fg_plane(frame), high_res_0: vec![frame.width as f32, frame.height as f32], high_res_1: vec![] })
    }
    fn decode(
        &self,
        _: &str,
        e: &effectcraft_render::cutout_store::Embedding,
        _: u64,
        (w, h): (u32, u32),
        _: &effectcraft_render::cutout_model::Decode,
        _: bool,
    ) -> Result<effectcraft_render::cutout_model::Decoded, String> {
        let (ew, eh) = (e.high_res_0.first().copied().unwrap_or(0.0) as usize, e.high_res_0.get(1).copied().unwrap_or(0.0) as usize);
        if ew * eh != e.top.len() || ew == 0 {
            return Err("not this stand-in's embedding".into());
        }
        Ok(effectcraft_render::cutout_model::Decoded { mask: plane_mask(&e.top, (ew, eh), cutout_mask_size(w, h)), logits: vec![0.0; 256 * 256], iou: 1.0 })
    }
    fn propagate(
        &self,
        pass: &effectcraft_render::cutout_prop::PassReq,
        src: &effectcraft_render::cutout_prop::PassSource,
        out: &mut dyn FnMut(effectcraft_render::cutout_prop::PassFrame) -> bool,
    ) -> Result<(), effectcraft_render::cutout_prop::PassError> {
        use effectcraft_render::cutout_prop::{PassError, PassFrame};
        for f in &pass.frames {
            let img = (src.pixels)(*f).ok_or_else(|| PassError::Failed(format!("source frame {f} couldn't be read")))?;
            let mask = plane_mask(&fg_plane(&img), (img.width as usize, img.height as usize), cutout_mask_size(pass.size.0, pass.size.1));
            if !out(PassFrame { index: *f, mask, iou: 1.0, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

/// The detector: one object (class 0, score 0.99) around each frame's foreground, if any.
pub struct ForegroundBox;

impl effectcraft_effects::ai_detect::Detector for ForegroundBox {
    fn detect(&self, _model: &str, confidence: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        Some(
            frames
                .iter()
                .map(|f| {
                    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
                    for y in 0..f.height {
                        for x in 0..f.width {
                            if f.data.get(f.idx(x, y)).and_then(palette_plane) == Some(true) {
                                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                            }
                        }
                    }
                    if x0 > x1 || confidence > 0.99 {
                        return vec![];
                    }
                    let (w, h) = (f.width.max(1) as f32, f.height.max(1) as f32);
                    vec![Obj { c: 0, s: 0.99, b: [x0 as f32 / w, y0 as f32 / h, x1 as f32 / w, y1 as f32 / h] }]
                })
                .collect(),
        )
    }
}

/// The restorer: the frame as it is.
pub struct Unchanged;

impl effectcraft_effects::ai_filters::Restorer for Unchanged {
    fn fingerprint(&self) -> u64 {
        FP | 5
    }
    fn restore(&self, _method: &str, _params: &BTreeMap<String, f64>, img: &Image) -> Option<Image> {
        Some(img.clone())
    }
    // The AI Upscale effect: bilinear, like the footage processor's stand-in.
    fn upscale(&self, _model: &str, factor: u8, img: &Image) -> Option<Image> {
        let f = u32::from(factor).clamp(1, 8);
        Some(bilinear(img, img.width.saturating_mul(f), img.height.saturating_mul(f)))
    }
}

// ---------------------------------------------------------------- speech

/// The recogniser: the workflow's scripted words, whatever the audio.
pub struct ScriptedWords {
    cfg: Config,
    record: Arc<Recording>,
}

impl Recognizer for ScriptedWords {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, req: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        self.record.recognised.lock().unwrap_or_else(PoisonError::into_inner).push(req.clone());
        if !progress(1.0, "scripted") {
            return Err("cancelled".into());
        }
        // `voices`: the words of the take this piece sounds like, at its voiced runs.
        let words = if self.cfg.scripts.is_empty() {
            self.cfg.words.clone()
        } else {
            let wav = crate::compare::read_wav(&req.wav)?;
            ScriptedRecognizer::with_scripts(self.cfg.scripts.clone()).words(&crate::compare::mono(&wav), wav.rate)
        };
        let (start, end) = (words.first().map_or(0.0, |w| w.start), words.last().map_or(0.0, |w| w.end));
        Ok(Recognised {
            language: req.language.clone().unwrap_or_else(|| self.cfg.language.clone()),
            // The model in the engine, as the real recogniser names it (Auto Captions
            // recognises again when the model changes).
            engine: format!("regress-scripted {}", req.model),
            segments: if words.is_empty() { vec![] } else { vec![RSegment { start, end, no_speech: 0.0, avg_logprob: 0.0, compression: 1.0 }] },
            words,
            aligned: req.align,
            note: String::new(),
        })
    }
    /// The scripted language (a detection isn't a recognition).
    fn detect(&self, _req: &Request, _progress: &dyn Fn(f64, &str) -> bool) -> Result<String, String> {
        Ok(self.cfg.language.clone())
    }
    /// Its pitch ([`pitch_class`]) as a one-hot embedding, so
    /// the synthetic voices (A at 110 Hz, B at 210 Hz) come out as two speakers.
    fn speaker_embed(&self, wav: &std::path::Path, spans: &[[f64; 2]], progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        self.record.embedded.lock().unwrap_or_else(PoisonError::into_inner).push(spans.len());
        let audio = crate::compare::read_wav(wav)?;
        let x = crate::compare::mono(&audio);
        if !progress(0.5, "scripted voices") {
            return Err("cancelled".into());
        }
        Ok(spans
            .iter()
            .map(|[a, b]| {
                let rate = f64::from(audio.rate);
                let (i, j) = (((a * rate) as usize).min(x.len()), ((b * rate) as usize).min(x.len()));
                let mut e = vec![0.0f32; PITCH_CLASSES];
                if let Some(slot) = e.get_mut(pitch_class(x.get(i..j).unwrap_or_default(), audio.rate)) {
                    *slot = 1.0;
                }
                e
            })
            .collect())
    }
    fn align(&self, _wav: &std::path::Path, words: &[String], _language: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        // Each word takes the next scripted word with the same text.
        let mut next = 0;
        Ok(words
            .iter()
            .map(|w| {
                let i = self.cfg.words.iter().skip(next).position(|s| s.text.eq_ignore_ascii_case(w))? + next;
                next = i + 1;
                self.cfg.words.get(i).map(|s| (s.start, s.end, 1.0))
            })
            .collect())
    }
}

/// A `synth_voice` script's words as the recogniser reports words.
pub fn script_words(s: &crate::media::Script) -> Vec<RWord> {
    s.words.iter().map(|w| RWord { text: w.text.clone(), start: w.start, end: w.end, conf: 1.0 }).collect()
}

/// The voiced runs of `x` (mono at `rate`), in seconds: 10 ms windows with an RMS
/// of at least −30 dBFS, runs split by quieter stretches of at least 120 ms, runs shorter than
/// 30 ms dropped (a click is not a word).
pub fn voiced_runs(x: &[f32], rate: u32) -> Vec<(f64, f64)> {
    const THRESHOLD: f64 = 0.031_622_776; // −30 dBFS
    const GAP: usize = 12; // windows (10 ms): a quieter stretch this long ends a run
    const MIN: usize = 3;
    let hop = (rate / 100).max(1) as usize;
    let loud: Vec<bool> =
        x.chunks(hop).map(|w| (w.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / w.len().max(1) as f64).sqrt() >= THRESHOLD).collect();
    let mut runs: Vec<(usize, usize)> = vec![];
    let mut i = 0;
    while i < loud.len() {
        if !loud.get(i).copied().unwrap_or(false) {
            i += 1;
            continue;
        }
        let start = i;
        while loud.get(i).copied().unwrap_or(false) {
            i += 1;
        }
        match runs.last_mut() {
            // A short dip inside a word: still the same run.
            Some(last) if start - last.1 < GAP => last.1 = i,
            _ => runs.push((start, i)),
        }
    }
    let s = |k: usize| (k * hop) as f64 / f64::from(rate.max(1));
    runs.into_iter().filter(|(a, b)| b - a >= MIN).map(|(a, b)| (s(a), s(b))).collect()
}

/// The recogniser of the dialogue workflows (plan item 3). It hears only a piece
/// WAV (Auto Captions doesn't say which take a piece came from), so it finds the piece's voiced
/// runs ([`voiced_runs`]) and names them after the script that lines up with them: the same
/// number of words and the smallest largest start difference (else the script closest in
/// length, in order). Each word takes its run's start and end. Deterministic, no model.
pub struct ScriptedRecognizer {
    scripts: Vec<Vec<RWord>>,
}

impl ScriptedRecognizer {
    pub fn with_script(words: Vec<RWord>) -> ScriptedRecognizer {
        ScriptedRecognizer { scripts: vec![words] }
    }

    pub fn with_scripts(scripts: Vec<Vec<RWord>>) -> ScriptedRecognizer {
        ScriptedRecognizer { scripts }
    }

    /// The words heard in `x` (mono at `rate`; seconds from its start).
    pub fn words(&self, x: &[f32], rate: u32) -> Vec<RWord> {
        let runs = voiced_runs(x, rate);
        if runs.is_empty() {
            return vec![];
        }
        let fit = |s: &Vec<RWord>| s.iter().zip(&runs).map(|(w, r)| (w.start - r.0).abs()).fold(0.0f64, f64::max);
        let best = self
            .scripts
            .iter()
            .filter(|s| s.len() == runs.len())
            .min_by(|a, b| fit(a).total_cmp(&fit(b)))
            .or_else(|| self.scripts.iter().min_by_key(|s| s.len().abs_diff(runs.len())));
        let Some(script) = best else { return vec![] };
        script.iter().zip(&runs).map(|(w, r)| RWord { text: w.text.clone(), start: r.0, end: r.1, conf: 1.0 }).collect()
    }
}

/// The embedding length of the stand-in voice model: one slot per octave of pitch
/// above 110 Hz (the synthetic voices: A 110 Hz, B 210 Hz).
pub const PITCH_CLASSES: usize = 8;

/// Which octave above 110 Hz the voiced part of `x` (mono at `rate`) is pitched in:
/// the median of the pitch of its loud 40 ms windows (the autocorrelation peak between 80 and
/// 400 Hz, a window counting when the peak is at least half the window's energy), `0` when none
/// is voiced. The 50 Hz hum of some takes lies under the search range.
pub fn pitch_class(x: &[f32], rate: u32) -> usize {
    let rate_f = f64::from(rate.max(1));
    let win = (rate_f * 0.04) as usize;
    let (lo, hi) = ((rate_f / 400.0) as usize, (rate_f / 80.0) as usize);
    let mut pitches: Vec<f64> = vec![];
    let mut at = 0;
    while at + win + hi < x.len() {
        let w = x.get(at..at + win).unwrap_or_default();
        let energy: f64 = w.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        if energy / win.max(1) as f64 > 1e-3 {
            let mut best = (0.0f64, 0usize);
            for lag in lo..=hi {
                let r: f64 = w.iter().zip(x.get(at + lag..at + lag + win).unwrap_or_default()).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
                if r > best.0 {
                    best = (r, lag);
                }
            }
            if best.1 > 0 && best.0 >= 0.5 * energy {
                pitches.push(rate_f / best.1 as f64);
            }
        }
        at += win / 2;
    }
    if pitches.is_empty() {
        return 0;
    }
    pitches.sort_by(f64::total_cmp);
    let median = pitches.get(pitches.len() / 2).copied().unwrap_or(110.0);
    ((median / 110.0).log2().round().max(0.0) as usize).min(PITCH_CLASSES - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_render::ai::{FrameInterpolator, FrameProcessor};

    #[test]
    fn stand_ins_are_deterministic_and_record_sizes() {
        let a = Image::filled(4, 2, [0.0, 0.0, 0.0, 1.0]);
        let b = Image::filled(4, 2, [1.0, 0.5, 0.0, 1.0]);
        let inst = install(&Config::default());
        let i = effectcraft_render::ai::interpolator().unwrap();
        let m = i.interpolate(0, &a, &b, 0.25).unwrap();
        assert_eq!(m.data[0], [0.25, 0.125, 0.0, 1.0]);
        let p = effectcraft_render::ai::processor().unwrap();
        let up = p.process(0, &[FrameProcess::Upscale { model: "compact".into(), factor: 2 }], &b).unwrap();
        assert_eq!((up.width, up.height), (8, 4));
        assert!(up.data.iter().all(|px| *px == [1.0, 0.5, 0.0, 1.0]));
        // AI Upscale's restorer call: bilinear too.
        let r = effectcraft_effects::ai_filters::restorer().unwrap();
        let up = r.upscale("compact", 4, &b).unwrap();
        assert_eq!((up.width, up.height), (16, 8));
        assert!(up.data.iter().all(|px| *px == [1.0, 0.5, 0.0, 1.0]));
        assert_eq!(*inst.record.interpolations.lock().unwrap(), 1);
        drop(inst);
        // Hold the turn again: a test running beside this one may install its stand-ins once it is free.
        let _turn = turn();
        assert!(effectcraft_render::ai::interpolator().is_none());
        // Bilinear interpolates between pixel centres.
        let mut ramp = Image::new(2, 1);
        ramp.data = vec![[0.0; 4], [1.0, 1.0, 1.0, 1.0]];
        let r = bilinear(&ramp, 4, 1);
        let reds: Vec<f32> = r.data.iter().map(|p| p[0]).collect();
        assert_eq!(reds, vec![0.0, 0.25, 0.75, 1.0]);
        let _ = (CrossFade { record: Arc::default() }.fingerprint(), Bilinear { record: Arc::default() }.fingerprint());
    }

    /// The stand-in voice model tells the synthetic voices apart by pitch: A (110 Hz,
    /// with the 50 Hz hum) and B (210 Hz), at the take's rate and at 16 kHz, in a middle span too.
    #[test]
    fn the_pitch_class_tells_voice_a_from_voice_b() {
        use crate::media::{SynthVoice, VOICE_RATE};
        let voice = |speaker: &str, hum: bool| {
            SynthVoice::from_params(&serde_json::json!({"speaker": speaker, "text": "hello there / how are you", "hum": hum, "seed": 3})).unwrap().samples()
        };
        let (a, b) = (voice("A", true), voice("B", false));
        let decimate = |x: &[f32]| x.iter().step_by(3).copied().collect::<Vec<f32>>();
        assert_eq!((pitch_class(&a, VOICE_RATE), pitch_class(&b, VOICE_RATE)), (0, 1));
        assert_eq!((pitch_class(&decimate(&a), 16_000), pitch_class(&decimate(&b), 16_000)), (0, 1));
        let mid = |x: &[f32]| decimate(x).get(8_000..24_000).unwrap_or_default().to_vec();
        assert_eq!((pitch_class(&mid(&a), 16_000), pitch_class(&mid(&b), 16_000)), (0, 1));
        // Silence has no pitch: class 0.
        assert_eq!(pitch_class(&[0.0; 16_000], 16_000), 0);
    }

    #[test]
    fn scripted_words_and_alignment() {
        let cfg =
            Config::from_json(Some(&serde_json::json!({"words": [{"text": "hello", "start": 0.1, "end": 0.4}, {"text": "there", "start": 0.5, "end": 0.9}]})))
                .unwrap();
        let inst = install(&cfg);
        let r = effectcraft_captions::speech::recognizer().unwrap();
        let out = r.recognise(&Request { model: "small".into(), ..Default::default() }, &|_, _| true).unwrap();
        assert_eq!(out.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["hello", "there"]);
        let al = r.align(std::path::Path::new("x.wav"), &["Hello".into(), "nope".into(), "there".into()], "en").unwrap();
        assert_eq!(al, vec![Some((0.1, 0.4, 1.0)), None, Some((0.5, 0.9, 1.0))]);
        assert_eq!(inst.record.to_json()["recognised"][0]["model"], "small");
        assert!(Config::from_json(Some(&serde_json::json!({"words": [{"text": "x"}]}))).is_err());
    }

    /// On `synth_voice` takes the stand-in names the voiced runs after the right
    /// script, each start within ±30 ms of it (at the take's rate and at Auto Captions' 16 kHz).
    #[test]
    fn the_scripted_recogniser_reads_a_synth_voice_take() {
        use crate::media::{SynthVoice, VOICE_RATE};
        let take = |text: &str, speaker: &str, hum: bool| {
            let v = SynthVoice::from_params(&serde_json::json!({"speaker": speaker, "text": text, "hum": hum})).unwrap();
            let words: Vec<RWord> = v.script().words.into_iter().map(|w| RWord { text: w.text, start: w.start, end: w.end, conf: 1.0 }).collect();
            (v.samples(), words)
        };
        let (a, aw) = take("hello there / how are you", "A", true);
        let (b, bw) = take("fine thanks / and you", "B", false);
        let rec = ScriptedRecognizer::with_scripts(vec![aw.clone(), bw.clone()]);
        // Every third sample: 16 kHz, as the pieces are.
        let decimate = |x: &[f32]| x.iter().step_by(3).copied().collect::<Vec<f32>>();
        for (x, want) in [(&a, &aw), (&b, &bw)] {
            for (samples, rate) in [(x.clone(), VOICE_RATE), (decimate(x), 16_000)] {
                let got = rec.words(&samples, rate);
                assert_eq!(got.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), want.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), "at {rate} Hz");
                for (g, w) in got.iter().zip(want) {
                    assert!((g.start - w.start).abs() <= 0.03, "`{}` at {:.3} s, scripted {:.3} s ({rate} Hz)", g.text, g.start, w.start);
                }
            }
        }
        // One script: in order; silence: nothing.
        assert_eq!(ScriptedRecognizer::with_script(bw.clone()).words(&b, VOICE_RATE).len(), bw.len());
        assert!(rec.words(&[0.0; 48_000], VOICE_RATE).is_empty());
        // The installed stand-in reads the piece WAV it is given.
        let cfg = Config { language: "en".into(), scripts: vec![aw.clone(), bw.clone()], ..Default::default() };
        let inst = install(&cfg);
        let dir = crate::refs::test_root().join(format!("recogniser-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("piece.wav");
        crate::compare::write_wav(&wav, &crate::compare::Audio { rate: 16_000, channels: 1, samples: decimate(&b) }).unwrap();
        let r = effectcraft_captions::speech::recognizer().unwrap();
        let out = r.recognise(&Request { wav, model: "small".into(), ..Default::default() }, &|_, _| true).unwrap();
        assert_eq!(out.words.len(), bw.len());
        assert_eq!(out.segments.len(), 1);
        drop(inst);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(Config::from_json(Some(&serde_json::json!({"voices": ["a"], "words": [{"text": "x", "start": 0, "end": 1}]}))).is_err());
        assert_eq!(Config::from_json(Some(&serde_json::json!({"voices": ["a1", "b1"]}))).unwrap().voices, ["a1", "b1"]);
    }
}
