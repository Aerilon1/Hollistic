//! The speech recogniser behind Auto Captions and Remove Filler Words, served by the ML
//! worker ([`crate::worker::MlHost`]): Whisper for the words (`recognise`), the MMS forced
//! aligner for their boundaries (`align`). No Python runs. Rust prepares the audio and cleans
//! the output around it (`effectcraft_captions::clean`).
//!
//! [`WorkerRecognizer`] is installed into `effectcraft_captions::speech` by
//! [`MlHost::ensure_installed`](crate::worker::MlHost::ensure_installed), so the app and the CLI
//! both caption without further set-up. A model that isn't downloaded yet is fetched by the
//! worker's `download` command on first use (into the models folder, verified), as the dialog
//! says; when that fails the error names the files and where they go.
//!
//! A recognition with alignment pins both models in the worker
//! ([`MlHost::pin_guard`], "Auto Captions") from its first request to the end of alignment.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use effectcraft_captions::speech::{Recognised, Recognizer, Request};
use effectcraft_ml_protocol::{
    AlignParams, AlignReply, AlignSegment, AudioRef, CheckParams, CheckReply, Command, DownloadParams, ErrorKind, Progress, RecogniseParams, RecogniseReply,
    SpeakerEmbedParams, SpeakerEmbedReply, Task, WordTimes,
};
use serde::de::DeserializeOwned;

use crate::sched::Sched;
use crate::worker::{MlError, MlHost};

/// The worker queue's label for recognition (Auto Captions, Remove Filler Words).
pub(crate) const RECOGNISE_LABEL: &str = "Auto Captions";
/// And for aligning given words.
const ALIGN_LABEL: &str = "Word alignment";

/// The longest a request may go without news (progress) before it is given up.
const QUIET_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// `check` answers at once once the worker runs; starting it can take a few seconds.
const CHECK_TIMEOUT: Duration = Duration::from_secs(120);
/// Registry id of the forced aligner.
pub const ALIGNER_ID: &str = "mms-fa";
/// Seconds of audio kept either side of a segment when it is aligned.
const ALIGN_PAD: f64 = 0.25;
/// Share of the progress bar the recogniser takes when alignment follows.
const RECOGNISE_SHARE: f64 = 0.8;
/// The longest a pre-warm is kept waiting for (dropping it cancels it).
const PREWARM_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Registry ids of Whisper model `name`'s weights and tokenizer.
pub fn whisper_ids(name: &str) -> [String; 2] {
    let n = name.trim().strip_prefix("whisper-").unwrap_or(name.trim());
    [format!("whisper-{n}"), format!("whisper-{n}-tokenizer")]
}

/// The aligner's weights, `bytes` long, in the models folder or PyTorch's hub
/// cache (the worker's `Dirs::locate` takes either, only at the registry's size).
fn aligner_on_disk(models: Option<&Path>, hub: Option<&Path>, bytes: u64) -> bool {
    let at = [models.map(|d| d.join(effectcraft_ml_protocol::ALIGNER_FILE)), hub.map(|d| d.join(effectcraft_ml_protocol::ALIGNER_HUB_FILE))];
    at.iter().flatten().any(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == bytes))
}

/// Where model `name`'s two files live under the models folder (the worker's registry layout:
/// `whisper/<name>/model.safetensors` and `tokenizer.json`).
pub fn whisper_files(models_dir: &Path, name: &str) -> [PathBuf; 2] {
    let dir = models_dir.join("whisper").join(name);
    [dir.join("model.safetensors"), dir.join("tokenizer.json")]
}

/// Progress for one stage of a request: maps the worker's events into `[from, to]` of the
/// caller's bar, keeps the last fraction during silence (the worker sends none while it loads a
/// model), and passes the caller's "cancel" back.
struct Stage<'a> {
    progress: &'a dyn Fn(f64, &str) -> bool,
    from: f64,
    to: f64,
    last: Cell<f64>,
}

impl<'a> Stage<'a> {
    fn new(progress: &'a dyn Fn(f64, &str) -> bool, from: f64, to: f64) -> Stage<'a> {
        Stage { progress, from, to, last: Cell::new(from) }
    }

    fn on(&self, p: Option<&Progress>) -> bool {
        match p {
            None => (self.progress)(self.last.get(), ""),
            Some(p) if p.fraction < 0.0 => (self.progress)(self.last.get(), &p.message),
            Some(p) => {
                let f = self.from + (self.to - self.from) * p.fraction.clamp(0.0, 1.0);
                self.last.set(f);
                (self.progress)(f, &p.message)
            }
        }
    }

    /// A download: the bar stays, the message counts.
    fn on_download(&self, p: Option<&Progress>) -> bool {
        match p {
            Some(p) if p.fraction >= 0.0 => (self.progress)(self.last.get(), &format!("{} ({:.0}%)", p.message, p.fraction * 100.0)),
            other => self.on(other),
        }
    }
}

/// The recogniser over the ML worker: the process-wide host ([`MlHost::global`], so a
/// re-installed host is picked up), or one given to [`WorkerRecognizer::with_host`].
#[derive(Default)]
pub struct WorkerRecognizer {
    host: Option<Arc<MlHost>>,
    /// When set, the requests ask the worker for its stage timings, which are
    /// added to this map (`recognise.<stage>`, `align.<stage>`, seconds). The benchmarks read it.
    timings: Option<Arc<Mutex<BTreeMap<String, f64>>>>,
    /// A pre-warm is in flight ([`Recognizer::prewarm`]): another isn't sent.
    prewarming: Arc<AtomicBool>,
}

fn text(e: MlError) -> String {
    match e {
        MlError::Cancelled => "cancelled".into(),
        other => other.to_string(),
    }
}

/// Run `command` and decode its reply. in the worker's `user` class, as `label`.
fn call<T: DeserializeOwned>(host: &MlHost, command: &Command, stage: &Stage, label: &'static str) -> Result<T, MlError> {
    host.call_sched(command, &Sched::user(label), &mut |p| stage.on(p), QUIET_TIMEOUT)?
        .decode()
        .map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
}

/// Download the registry models among `ids` that aren't present. `hint` says where to put
/// them by hand when that fails.
fn download_missing(host: &MlHost, ids: &[String], stage: &Stage, hint: &str) -> Result<(), String> {
    let check = Command::Check(CheckParams { models: Some(ids.to_vec()), verify: false });
    let reply: CheckReply = host.call_as(&check, CHECK_TIMEOUT).map_err(text)?;
    for m in reply.models.iter().filter(|m| !m.present) {
        // Nothing downloads without being asked: say which component is needed (the UI
        // offers it; `setup.autoDownload` lets agents and scripts download on demand).
        if !effectcraft_components::auto_download() {
            return Err(match effectcraft_components::component_of_file(&m.id) {
                Some(c) => effectcraft_components::needs_download_text(c),
                None => format!("{} isn't downloaded. {hint}", m.id),
            });
        }
        let fail = |why: String| format!("{} ({}) isn't downloaded and {why}. {hint}", m.id, m.file);
        if !m.downloadable {
            return Err(fail("can't be downloaded here (there is no folder to keep it in: choose one in Help ▸ AI Add-ons ▸ Change folder…)".into()));
        }
        let dl = Command::Download(DownloadParams { model: m.id.clone(), mirror: None });
        match host.call(&dl, &mut |p| stage.on_download(p), QUIET_TIMEOUT) {
            Ok(_) => {}
            Err(MlError::Cancelled) => return Err("cancelled".into()),
            Err(e) => return Err(fail(format!("downloading it failed: {e}"))),
        }
    }
    Ok(())
}

/// Run `command`; when the worker says a model is missing, download `ids` and try once more.
fn with_models<T: DeserializeOwned>(host: &MlHost, command: &Command, ids: &[String], stage: &Stage, hint: &str, label: &'static str) -> Result<T, String> {
    match call(host, command, stage, label) {
        Err(MlError::Failed { kind: ErrorKind::MissingModel, .. }) => {
            download_missing(host, ids, stage, hint)?;
            call(host, command, stage, label).map_err(text)
        }
        other => other.map_err(text),
    }
}

impl WorkerRecognizer {
    /// A recogniser on `host` instead of the process-wide one.
    pub fn with_host(host: Arc<MlHost>) -> WorkerRecognizer {
        WorkerRecognizer { host: Some(host), ..WorkerRecognizer::default() }
    }

    /// Collect the worker's stage timings into `sink` (see the field).
    pub fn with_timings(mut self, sink: Arc<Mutex<BTreeMap<String, f64>>>) -> WorkerRecognizer {
        self.timings = Some(sink);
        self
    }

    /// Add a reply's stage timings to the sink, under `<command>.<stage>`.
    fn note_timings(&self, command: &str, reply: Option<&BTreeMap<String, f64>>) {
        let (Some(sink), Some(reply)) = (&self.timings, reply) else { return };
        let mut sink = sink.lock().unwrap_or_else(PoisonError::into_inner);
        for (stage, seconds) in reply {
            *sink.entry(format!("{command}.{stage}")).or_insert(0.0) += seconds;
        }
    }

    fn host(&self) -> Result<Arc<MlHost>, String> {
        self.host.clone().or_else(MlHost::global).ok_or_else(|| "AI runtime: the ML worker host isn't installed".to_string())
    }

    fn whisper_hint(host: &MlHost, name: &str) -> String {
        let dir = host
            .runtime()
            .models_dir
            .as_ref()
            .map(|d| d.join("whisper").join(name).display().to_string())
            .unwrap_or_else(|| format!("<models folder>\\whisper\\{name}"));
        format!("Download model.safetensors and tokenizer.json from https://huggingface.co/openai/whisper-{name} into {dir}.")
    }

    fn aligner_hint(host: &MlHost) -> String {
        let dir = host.runtime().models_dir.as_ref().map(|d| d.join("mms").display().to_string()).unwrap_or_else(|| "<models folder>\\mms".into());
        format!("Put torchaudio's MMS_FA model.pt in {dir}.")
    }

    /// Refine `r`'s word times with the aligner, segment by segment (±0.25 s of audio).
    /// `provisional`: the words came with segment times (`wordTimes: segment`), so
    /// a word the aligner leaves out is placed between its aligned neighbours by its length
    /// ([`interpolate_unaligned`]) instead of keeping its own time.
    /// Across `lease`'s two cards when that wins ([`split::align`]).
    fn align_words(
        &self,
        host: &MlHost,
        wav: &Path,
        r: &mut RecogniseReply,
        stage: &Stage,
        provisional: bool,
        lease: Option<&crate::split::Lease>,
    ) -> Result<(), String> {
        let mut order: Vec<usize> = Vec::new();
        let mut segments = Vec::new();
        for (k, s) in r.segments.iter().enumerate() {
            let idx: Vec<usize> = r.words.iter().enumerate().filter(|(_, w)| w.seg as usize == k).map(|(i, _)| i).collect();
            if idx.is_empty() {
                continue;
            }
            segments.push(AlignSegment {
                start: Some((s.start - ALIGN_PAD).max(0.0)),
                end: Some(s.end + ALIGN_PAD),
                words: idx.iter().filter_map(|&i| r.words.get(i).map(|w| w.text.clone())).collect(),
            });
            order.extend(idx);
        }
        if segments.is_empty() {
            return Ok(());
        }
        let language = Some(r.language.clone()).filter(|l| !l.is_empty());
        let params = AlignParams { audio: AudioRef::Path(wav.display().to_string()), language, segments, timings: self.timings.is_some() };
        let hint = Self::aligner_hint(host);
        let on = |f: f64, m: &str| stage.on(Some(&Progress { fraction: f, message: m.to_string(), ..Progress::default() }));
        let tried = lease.and_then(|l| split::align(host, l, &params, &hint, &on));
        let a: AlignReply = split::or_one_request(tried, "alignment", || {
            with_models(host, &Command::Align(params.clone()), &[ALIGNER_ID.to_string()], stage, &hint, RECOGNISE_LABEL)
        })?;
        self.note_timings("align", a.timings.as_ref());
        let mut aligned = vec![false; r.words.len()];
        for (i, placed) in order.into_iter().zip(a.words) {
            if let (Some(w), Some(p)) = (r.words.get_mut(i), placed) {
                w.start = p.start;
                w.end = p.end;
                if let Some(f) = aligned.get_mut(i) {
                    *f = true;
                }
            }
        }
        let mut times: Vec<(f64, f64)> = r.words.iter().map(|w| (w.start, w.end)).collect();
        if provisional {
            let chars: Vec<usize> = r.words.iter().map(|w| w.text.chars().count()).collect();
            let segs: Vec<u32> = r.words.iter().map(|w| w.seg).collect();
            interpolate_unaligned(&mut times, &aligned, &chars, &segs);
        } else {
            keep_between_aligned(&mut times, &aligned);
        }
        for (w, (a, b)) in r.words.iter_mut().zip(times) {
            (w.start, w.end) = (a, b);
        }
        Ok(())
    }
}

impl Recognizer for WorkerRecognizer {
    fn check(&self) -> Result<(), String> {
        let host = self.host()?;
        if let Some(p) = host.problem() {
            return Err(p);
        }
        if host.runtime().models_dir.is_none() {
            return Err("AI runtime: there is no folder for the AI add-ons (choose one in Help ▸ AI Add-ons ▸ Change folder…)".into());
        }
        Ok(())
    }

    fn recognise(&self, req: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        let host = self.host()?;
        let name = req.model.trim().strip_prefix("whisper-").unwrap_or(req.model.trim()).to_string();
        let name = if name.is_empty() { effectcraft_captions::speech::DEFAULT_MODEL.to_string() } else { name };
        let params = RecogniseParams {
            audio: AudioRef::Path(req.wav.display().to_string()),
            model: Some(name.clone()),
            language: req.language.clone(),
            hotwords: req.hotwords.clone(),
            verbatim: req.verbatim,
            hint: None,
            vad: None,
            fallback: None,
            language_only: false,
            timings: self.timings.is_some(),
            // The aligner sets the word times anyway: Whisper's own timing pass is
            // skipped (provisional times by segment).
            // And not for a translation, which nothing aligns (Whisper times it).
            word_times: (req.align && !req.translate).then_some(WordTimes::Segment),
            // empty: the worker's default for its device.
            quality: effectcraft_ml_protocol::Quality::parse(&req.quality),
            vad_model: None,
            // English words of any speech.
            task: req.translate.then_some(Task::Translate),
            split: None,
        };
        let provisional = params.word_times == Some(WordTimes::Segment);
        // A translation is never aligned (the aligner aligns the words spoken).
        let align = req.align && !req.translate;
        let share = if align { RECOGNISE_SHARE } else { 1.0 };
        // Whisper and the aligner stay loaded from the first request to the end of
        // alignment: another AI job's room between the two requests would unload them (and the
        // next run would load them again). Released on every way out of here.
        // Not where the worker keeps one model loaded (a 6 GB card): there a pinned Whisper
        // stayed beside the aligner (5.5 GB of 6 with another model's leftovers) instead of
        // making way. Before the worker's first `hello` that is known once recognition has run.
        let mut held = (align && host.keeps_several_models() != Some(false)).then(|| {
            let [weights, _] = whisper_ids(&name);
            host.pin_guard([weights, ALIGNER_ID.to_string()], RECOGNISE_LABEL)
        });
        let stage = Stage::new(progress, 0.0, share);
        // Long speech across both cards when that wins (`split`), else one request.
        let mut lease = split::lease_for(&host, &req.wav);
        let tried = lease.as_ref().map(|l| {
            let on = |f: f64, m: &str| stage.on(Some(&Progress { fraction: f, message: m.to_string(), ..Progress::default() }));
            split::recognise(&host, l, &params, &whisper_ids(&name), &Self::whisper_hint(&host, &name), &on)
        });
        // A split that failed frees both cards before the one request.
        if tried.as_ref().is_some_and(|t| t.as_ref().is_err_and(|e| e != "cancelled")) {
            lease = None;
        }
        let mut r: RecogniseReply = split::or_one_request(tried, "recognition", || {
            with_models(&host, &Command::Recognise(params.clone()), &whisper_ids(&name), &stage, &Self::whisper_hint(&host, &name), RECOGNISE_LABEL)
        })?;
        self.note_timings("recognise", r.timings.as_ref());
        if host.keeps_several_models() == Some(false) {
            drop(held.take());
        }
        let (mut aligned, mut note) = (false, String::new());
        // No speech: no words, language "" — nothing to align.
        if align && !r.words.is_empty() {
            let stage = Stage::new(progress, share, 1.0);
            match self.align_words(&host, &req.wav, &mut r, &stage, provisional, lease.as_ref()) {
                Ok(()) => aligned = true,
                Err(e) if e == "cancelled" => return Err(e),
                // The recogniser's own times stay.
                Err(e) => {
                    // They were only provisional: recognise again with Whisper's own
                    // word timing, so the result without the aligner is as before.
                    if provisional {
                        let dtw = RecogniseParams { word_times: Some(WordTimes::Dtw), ..params };
                        let cmd = Command::Recognise(dtw);
                        match with_models::<RecogniseReply>(&host, &cmd, &whisper_ids(&name), &stage, &Self::whisper_hint(&host, &name), RECOGNISE_LABEL) {
                            Ok(again) => {
                                self.note_timings("recognise", again.timings.as_ref());
                                r = again;
                            }
                            Err(e) if e == "cancelled" => return Err(e),
                            Err(e) => log::warn!("recognising again with Whisper's word timing failed: {e}"),
                        }
                    }
                    note = format!("alignment skipped: {e}");
                }
            }
        }
        Ok(Recognised {
            language: r.language,
            engine: if aligned { format!("{} + {ALIGNER_ID}", r.engine) } else { r.engine },
            words: r.words.into_iter().map(|w| effectcraft_captions::speech::RWord { text: w.text, start: w.start, end: w.end, conf: w.conf }).collect(),
            segments: r
                .segments
                .into_iter()
                .map(|s| effectcraft_captions::speech::RSegment {
                    start: s.start,
                    end: s.end,
                    no_speech: s.no_speech,
                    avg_logprob: s.avg_logprob,
                    compression: s.compression,
                })
                .collect(),
            aligned,
            note,
        })
    }

    /// The worker only detects (`languageOnly`): one window, no words.
    fn detect(&self, req: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<String, String> {
        let host = self.host()?;
        let name = req.model.trim().strip_prefix("whisper-").unwrap_or(req.model.trim()).to_string();
        let name = if name.is_empty() { effectcraft_captions::speech::DEFAULT_MODEL.to_string() } else { name };
        let params = RecogniseParams {
            audio: AudioRef::Path(req.wav.display().to_string()),
            model: Some(name.clone()),
            language: None,
            hotwords: vec![],
            verbatim: false,
            hint: None,
            vad: None,
            fallback: None,
            language_only: true,
            timings: false,
            word_times: None,
            quality: None,
            vad_model: None,
            task: None,
            split: None,
        };
        let stage = Stage::new(progress, 0.0, 1.0);
        let r: RecogniseReply =
            with_models(&host, &Command::Recognise(params), &whisper_ids(&name), &stage, &Self::whisper_hint(&host, &name), RECOGNISE_LABEL)?;
        Ok(r.language)
    }

    fn align(&self, wav: &Path, words: &[String], language: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        let host = self.host()?;
        let cmd = Command::Align(AlignParams {
            audio: AudioRef::Path(wav.display().to_string()),
            language: Some(language.to_string()).filter(|l| !l.is_empty()),
            segments: vec![AlignSegment { start: None, end: None, words: words.to_vec() }],
            timings: false,
        });
        let quiet = |_: f64, _: &str| true;
        let a: AlignReply = with_models(&host, &cmd, &[ALIGNER_ID.to_string()], &Stage::new(&quiet, 0.0, 1.0), &Self::aligner_hint(&host), ALIGN_LABEL)?;
        Ok(a.words.into_iter().map(|w| w.map(|w| (w.start, w.end, w.conf))).collect())
    }

    /// The Whisper models (names and sizes as the worker's registry has them) and whether both of
    /// each one's files are in the models folder. Read from disk: never waits for the worker.
    fn models(&self) -> Vec<(String, bool, u32)> {
        let dir = self.host().ok().and_then(|h| h.runtime().models_dir.clone());
        effectcraft_captions::speech::MODELS
            .iter()
            .map(|(m, mb)| {
                let have =
                    dir.as_deref().is_some_and(|d| whisper_files(d, m).iter().all(|f| std::fs::metadata(f).is_ok_and(|md| md.is_file() && md.len() > 0)));
                (m.to_string(), have, *mb)
            })
            .collect()
    }

    /// The aligner is where the worker looks for it (PyTorch's hub
    /// cache too, which held the user's copy).
    fn aligner_downloaded(&self) -> Option<bool> {
        let rt = self.host().ok()?.runtime().clone();
        let models = rt.models_dir.clone();
        // Hollistic: a portable copy's worker doesn't look in the hub cache (`Runtime::portable`).
        let hub = if rt.portable { None } else { effectcraft_ml_protocol::torch_hub_dir(&|k| std::env::var_os(k)) };
        Some(aligner_on_disk(models.as_deref(), hub.as_deref(), effectcraft_ml_protocol::ALIGNER_BYTES))
    }

    /// Whisper `model` and the aligner loaded by the worker's `preload`
    /// (prefetch class, behind every viewer, export and user job, never unloading a model
    /// used in the last minute). Nothing is downloaded for it (an absent model just fails), and
    /// an older worker's `bad_request` means no pre-warm. The job is kept (dropping it would
    /// cancel it) on a thread until it ends; one pre-warm at a time.
    fn prewarm(&self, model: &str) {
        let Ok(host) = self.host() else { return };
        if self.prewarming.swap(true, Ordering::SeqCst) {
            return;
        }
        let name = model.trim().strip_prefix("whisper-").unwrap_or(model.trim());
        let name = if name.is_empty() { effectcraft_captions::speech::DEFAULT_MODEL } else { name };
        let [weights, _] = whisper_ids(name);
        let flag = self.prewarming.clone();
        let mut job = match host.preload(vec![weights, ALIGNER_ID.to_string()], RECOGNISE_LABEL) {
            Ok(job) => job,
            Err(e) => {
                log::info!("pre-warming the speech models: {e}");
                flag.store(false, Ordering::SeqCst);
                return;
            }
        };
        let keep = move || {
            let started = std::time::Instant::now();
            while !job.is_finished() && started.elapsed() < PREWARM_TIMEOUT {
                for e in job.poll() {
                    if let effectcraft_ml_protocol::Event::Error(f) = e {
                        log::info!("pre-warming the speech models: {}", f.error);
                    }
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            flag.store(false, Ordering::SeqCst);
        };
        if let Err(e) = std::thread::Builder::new().name("captions-prewarm".into()).spawn(keep) {
            log::info!("pre-warming the speech models: {e}");
            self.prewarming.store(false, Ordering::SeqCst);
        }
    }

    /// [`MlHost::speaker_embed`] on the host.
    fn speaker_embed(&self, wav: &Path, spans: &[[f64; 2]], progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        self.host()?.speaker_embed(wav, spans, progress)
    }
}

/// The ECAPA voice model's registry id (`speakerEmbed` needs it; Find Speakers never downloads it).
pub const SPEAKER_MODEL_ID: &str = "ecapa-voxceleb";
/// The worker queue's label for telling speakers apart.
const SPEAKERS_LABEL: &str = "Find Speakers";

impl MlHost {
    /// The L2-normalised ECAPA embedding of each of `spans` (`[start, end]`
    /// seconds from the start of the WAV `wav`), through the worker's `speakerEmbed`. The model
    /// is never downloaded here: when it is missing the error says where to get it. `progress`
    /// as [`Recognizer::recognise`]'s.
    pub fn speaker_embed(&self, wav: &Path, spans: &[[f64; 2]], progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        if spans.is_empty() {
            return Ok(vec![]);
        }
        let cmd = Command::SpeakerEmbed(SpeakerEmbedParams { audio: AudioRef::Path(wav.display().to_string()), spans: spans.to_vec() });
        let stage = Stage::new(progress, 0.0, 1.0);
        let reply: SpeakerEmbedReply = match call(self, &cmd, &stage, SPEAKERS_LABEL) {
            Err(MlError::Failed { kind: ErrorKind::MissingModel, .. }) => {
                return Err(format!("Speaker finder needs a download first (Help ▸ AI Add-ons; {SPEAKER_MODEL_ID})"));
            }
            other => other.map_err(text)?,
        };
        if reply.embeddings.len() != spans.len() {
            return Err(format!("the ML worker answered {} embeddings for {} spans", reply.embeddings.len(), spans.len()));
        }
        Ok(reply.embeddings)
    }
}

/// Words the aligner left alone (a number it couldn't spell, a squeezed word)
/// keep the transcriber's own times, clamped between their aligned neighbours so they never
/// overlap them; the aligned words keep theirs. `times` (start, end) in word order.
/// Between aligned neighbours that touch, the word gets no length at the boundary;
/// between neighbours that overlap, its start stays between theirs: its time can't land out of
/// order.
pub(crate) fn keep_between_aligned(times: &mut [(f64, f64)], aligned: &[bool]) {
    let n = times.len();
    for i in 0..n {
        if aligned.get(i).copied().unwrap_or(true) {
            continue;
        }
        let prev = (0..i).rev().find(|&j| aligned.get(j).copied().unwrap_or(false)).and_then(|j| times.get(j)).copied();
        let next = (i + 1..n).find(|&j| aligned.get(j).copied().unwrap_or(false)).and_then(|j| times.get(j)).copied();
        let lo = prev.map_or(f64::NEG_INFINITY, |t| t.1);
        let hi = next.map_or(f64::INFINITY, |t| t.0);
        if hi <= lo {
            // No room between the neighbours (both exist: `hi` and `lo` are finite).
            let (ps, ns) = (prev.map_or(lo, |t| t.0), hi);
            if let Some(t) = times.get_mut(i) {
                *t = if hi >= lo - 1e-9 {
                    (lo, lo)
                } else {
                    let a = t.0.clamp(ps.min(ns), ns.max(ps));
                    (a, t.1.max(a))
                };
            }
            continue;
        }
        if let Some(t) = times.get_mut(i) {
            let a = t.0.clamp(lo, hi);
            *t = (a, t.1.clamp(a, hi));
        }
    }
}

/// Words the aligner left alone between two aligned words of their own segment
/// share the gap between those neighbours by their length in characters (`chars`); the rest
/// (at a segment's edge, or with no gap) are kept between their aligned neighbours as
/// [`keep_between_aligned`] does. `times` (start, end), `aligned` and `segs` (segment index) in
/// word order.
pub(crate) fn interpolate_unaligned(times: &mut [(f64, f64)], aligned: &[bool], chars: &[usize], segs: &[u32]) {
    let n = times.len();
    let is_aligned = |i: usize| aligned.get(i).copied().unwrap_or(true);
    let mut placed: Vec<bool> = (0..n).map(is_aligned).collect();
    let mut i = 0;
    while i < n {
        if is_aligned(i) {
            i += 1;
            continue;
        }
        let first = i;
        while i < n && !is_aligned(i) {
            i += 1;
        }
        let (Some(before), after) = (first.checked_sub(1), i) else { continue };
        if after >= n {
            continue;
        }
        let seg = segs.get(before).copied();
        if (first..=after).any(|k| segs.get(k).copied() != seg) {
            continue;
        }
        let (Some(lo), Some(hi)) = (times.get(before).map(|t| t.1), times.get(after).map(|t| t.0)) else { continue };
        if hi <= lo {
            continue;
        }
        let total = (first..after).map(|k| chars.get(k).copied().unwrap_or(1).max(1)).sum::<usize>().max(1) as f64;
        let mut t = lo;
        for k in first..after {
            let d = (hi - lo) * chars.get(k).copied().unwrap_or(1).max(1) as f64 / total;
            if let Some(x) = times.get_mut(k) {
                *x = (t, t + d);
            }
            if let Some(p) = placed.get_mut(k) {
                *p = true;
            }
            t += d;
        }
    }
    keep_between_aligned(times, &placed);
}

/// Install the worker recogniser as the process's speech recogniser.
pub fn install() {
    effectcraft_captions::speech::install(Some(Arc::new(WorkerRecognizer::default())));
}

#[cfg(test)]
mod tests;

// Auto Captions across both cards.
mod split;
