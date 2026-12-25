//! AI Add-ons ▸ Details for experts (it was Window ▸ AI Engine): the frame engine's model table (interpolation,
//! upscaling and restoration models with their installed / missing / downloadable state, size,
//! licence, Download with progress and Cancel) and the memory meter (video memory in use, the
//! models loaded in the worker, Free GPU Memory).
//!
//! Nothing here waits: the worker is asked through async jobs (`check`, `download`)
//! that the panel polls every frame, and the meter reads `MlHost::vitals` (a status question the
//! host repeats every few seconds, which neither starts the worker nor keeps it from stopping
//! for idleness). The table reads the worker's `check` reply; before the worker has answered
//! (it is not started just for the panel) it shows what the files on disk say
//! (`runtime::{interp,upscale,restore}_models_installed`, the same quick look the AI Processing
//! dialog uses). a model
//! without any download source (an export made by hand) says where its file goes; a model
//! that is an AI add-on downloads through it (`panels::addons`), and the table links AI Add-ons; the end of a check or of a download refreshes what the Auto
//! model choices resolve to (`effectcraft_aibridge::defaults::refresh`). Free GPU
//! Memory runs the `ai.freeGpuMemory` command (the worker is not started for it) and shows its
//! answer in the note line. in a background task (`wait: false`): the
//! worker's `unload` can wait on the device, and the window must not.
//!
//! Automation ids: `aiModels.check`, `aiModels.status`, `aiModels.<model>.download` /
//! `.cancel` / `.state` / `.failure`, `aiModels.more.<family>`, `aiMemory.meter`, `aiMemory.loaded`, `aiMemory.evictions` (P8b), `aiMemory.free`;
//! `aiMemory.reserve`, `aiMemory.costs` (rows `aiMemory.costs.row.<n>`), `aiMemory.oomRetry`, `aiMemory.spill`.
//! `aiMemory.profile` (the worker's memory profile and the AI memory setting),
//! `aiMemory.overBudget` (the last job that planned more than the whole AI budget).
//! `aiMemory.allowance` (the hardware allowance in effect).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_aibridge::runtime::{self, Runtime};
use effectcraft_aibridge::worker::{MlHost, MlJob, WorkerState, WorkerStatus};
use effectcraft_ml_protocol::{
    CheckParams, CheckReply, Command, DETECT_MODELS, DownloadParams, Event, HelloReply, INTERP_MODELS, ModelStatus, RESTORE_MODELS, SEGMENT_MODELS,
    UPSCALE_MODELS,
};
use egui::{Align, Color32, Layout, RichText, Ui};

use crate::EffectcraftApp;

/// How often the meter asks the running worker for its video memory.
const VITALS_EVERY: Duration = Duration::from_secs(3);
/// How long the on-disk quick look is reused.
const LOCAL_TTL: Duration = Duration::from_secs(3);

/// Why a model can't be downloaded: no source for it here (followed by where an expert can put
/// its files).
pub const MIRROR_HINT: &str = "Not available for download.";
/// Why a model has nothing to download at all.
const NO_EXPORT_HINT: &str = "Not available for download: this copy of Hollistic lists no file for it.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Interpolation,
    Upscaling,
    Restoration,
    /// Scene cuts and optical flow (Auto Clip, Remove Dead Frames).
    Analysis,
    /// Mattes (AI Matte, Roto Brush's Animation matte).
    Matte,
    /// Object detection (Layer ▸ Detect Objects).
    Detection,
    /// Voice Isolation's models (Layer ▸ Audio ▸ Isolate Voice): Fast's four
    /// DeepFilterNet3 files and Best's separation export, all installed by hand.
    Audio,
}

/// The analysis models (`cuts`, `dedup`).
const ANALYSIS_MODELS: &[&str] = &["maxxvit", "flownets"];

impl Family {
    const ALL: [Family; 7] = [Family::Interpolation, Family::Upscaling, Family::Restoration, Family::Analysis, Family::Matte, Family::Detection, Family::Audio]; // Audio

    fn title(self) -> &'static str {
        match self {
            Family::Interpolation => "Interpolation",
            Family::Upscaling => "Upscaling",
            Family::Restoration => "Restoration",
            Family::Analysis => "Analysis",
            Family::Matte => "Matte",
            Family::Detection => "Object Detection",
            Family::Audio => "Audio",
        }
    }

    fn methods(self) -> &'static [&'static str] {
        match self {
            Family::Interpolation => INTERP_MODELS,
            Family::Upscaling => UPSCALE_MODELS,
            Family::Restoration => RESTORE_MODELS,
            Family::Analysis => ANALYSIS_MODELS,
            Family::Matte => SEGMENT_MODELS,
            Family::Detection => DETECT_MODELS,
            Family::Audio => effectcraft_ml_protocol::SEPARATE_MODELS, // `dfn3`, `htdemucs`
        }
    }

    /// Whether registry id `id` is one of `method`'s files: [`is_export`]; FlowNetS's
    /// checkpoint by its name.
    fn owns(self, method: &str, id: &str) -> bool {
        match self {
            Family::Analysis => id == method || is_export(method, id),
            // Fast: `dfn3-enc`, `-erb-dec`, `-df-dec`, `-config`; Best: `htdemucs-vocals`.
            Family::Audio => id.strip_prefix(method).and_then(|r| r.strip_prefix('-')).is_some_and(|r| match method {
                "dfn3" => matches!(r, "enc" | "erb-dec" | "df-dec" | "config"),
                _ => r == "vocals",
            }),
            _ => is_export(method, id),
        }
    }

    /// What the method is called in the panels and dialogs.
    fn label(self, method: &str) -> String {
        match self {
            // RIFE 4.25.
            Family::Interpolation => effectcraft_aibridge::model_label(method),
            Family::Upscaling => crate::panels::ai_process::UPSCALERS.iter().find(|(m, _)| *m == method).map_or(method, |(_, l)| l).to_string(),
            Family::Restoration => crate::panels::ai_process::RESTORE_METHODS.iter().find(|(m, ..)| *m == method).map_or(method, |(_, l, _)| l).to_string(),
            Family::Analysis => match method {
                "maxxvit" => "Scene cuts (MaxxViT)".into(),
                "flownets" => "Optical flow (FlowNetS)".into(),
                m => m.to_string(),
            },
            Family::Matte => effectcraft_engine::effects::ai_matte::MODELS.iter().find(|(m, _)| *m == method).map_or(method, |(_, l)| l).to_string(),
            // The weights' licence travels with the name (the table shows each file's too).
            Family::Detection => effectcraft_engine::effects::ai_detect::MODELS
                .iter()
                .find(|(m, _)| *m == method)
                .map_or(method.to_string(), |(_, l)| format!("{l}, GPL-3.0 weights")),
            Family::Audio => match method {
                "dfn3" => "Voice Isolation Fast (DeepFilterNet3)".into(),
                "htdemucs" => "Voice Isolation Best (vocals separation)".into(),
                m => m.to_string(),
            },
        }
    }
}

/// Whether registry id `id` is an export of `method`: `<method>-[ens-][s0.5-|s2-](fp16|fp32)`
/// (`vision::interp::variant_id`, `upscale`'s and `restore`'s ids). `rife4.22-lite-fp16` is an
/// export of `rife4.22-lite`, not of `rife4.22`.
pub fn is_export(method: &str, id: &str) -> bool {
    let Some(rest) = id.strip_prefix(method).and_then(|r| r.strip_prefix('-')) else { return false };
    let rest = rest.strip_prefix("ens-").unwrap_or(rest);
    let rest = rest.strip_prefix("s0.5-").or_else(|| rest.strip_prefix("s2-")).unwrap_or(rest);
    matches!(rest, "fp16" | "fp32")
}

/// Where a model stands.
#[derive(Clone, Debug, PartialEq)]
pub enum RowState {
    /// Every registered file is there.
    Installed,
    /// Some of the registered files are there.
    Partial { present: usize, total: usize },
    /// Registered, none there.
    Missing,
    /// Nothing is registered for it (no export to download or find).
    NoExport,
    /// The worker has not been asked: whether a file is on disk.
    OnDisk(bool),
}

/// One model of the table.
#[derive(Clone, Debug)]
pub struct Row {
    pub family: Family,
    pub method: &'static str,
    pub label: String,
    pub state: RowState,
    /// The registered files, with the worker's view of them (empty before the first `check`).
    pub files: Vec<ModelStatus>,
    pub licence: String,
    /// Bytes of all registered files / of the ones that are missing.
    pub size: u64,
    pub missing_size: u64,
    /// Registry ids of the files that are missing.
    pub missing: Vec<String>,
    /// Every missing file has a source (a mirror, for the relative ones).
    pub downloadable: bool,
    /// One of its files is in the worker's memory.
    pub loaded: bool,
    /// The missing files have no download source at all (installed by hand), and
    /// those files (relative to the frame weights folder).
    pub manual: bool,
    pub manual_files: Vec<String>,
    /// A Large depth model's fused-attention export is installed (any Detail runs).
    pub fused: bool,
}

/// What the files on disk say, per family (the quick look).
#[derive(Clone, Debug, Default)]
pub struct OnDisk {
    pub interp: Vec<String>,
    pub upscale: Vec<String>,
    pub restore: Vec<String>,
    /// The interpolation models with an ensemble export (`runtime::interp_ensemble_installed`).
    pub interp_ensemble: Vec<String>,
}

impl OnDisk {
    pub fn read(rt: &Runtime) -> OnDisk {
        OnDisk {
            interp: runtime::interp_models_installed(rt),
            upscale: runtime::upscale_models_installed(rt),
            restore: runtime::restore_models_installed(rt),
            interp_ensemble: runtime::interp_ensemble_installed(rt),
        }
    }

    fn has(&self, family: Family, method: &str) -> bool {
        let list = match family {
            Family::Interpolation => &self.interp,
            Family::Upscaling => &self.upscale,
            Family::Restoration => &self.restore,
            // No quick look: the worker's `check` tells.
            Family::Analysis | Family::Matte | Family::Detection | Family::Audio => return false, // Audio
        };
        list.iter().any(|m| m == method)
    }
}

/// The table: every interpolation, upscaling and restoration model, from the worker's `check`
/// reply when there is one, else from the files on disk. `loaded` = the worker's loaded ids.
pub fn rows(reply: Option<&CheckReply>, disk: &OnDisk, loaded: &[String]) -> Vec<Row> {
    let mut out = vec![];
    for family in Family::ALL {
        // Retired models are hidden entries: no row.
        for &method in family.methods().iter().filter(|m| !effectcraft_ml_protocol::retired_model(m)) {
            let label = family.label(method);
            let mut row = Row {
                family,
                method,
                label,
                state: RowState::OnDisk(disk.has(family, method)),
                files: vec![],
                licence: String::new(),
                size: 0,
                missing_size: 0,
                missing: vec![],
                downloadable: false,
                loaded: false,
                manual: false,
                manual_files: vec![],
                fused: false,
            };
            if let Some(r) = reply {
                row.files = r.models.iter().filter(|m| family.owns(method, &m.id)).cloned().collect();
                // A Large depth model's fused export is told apart: the row's state
                // counts the plain files, and the fused files installed make the row installed.
                let fused: Vec<ModelStatus> = row.files.iter().filter(|m| m.id.contains("-fused-")).cloned().collect();
                row.fused = !fused.is_empty() && fused.iter().all(|m| m.present);
                row.files.retain(|m| !m.id.contains("-fused-"));
                let present = row.files.iter().filter(|m| m.present).count();
                let total = row.files.len();
                row.state = match (present, total) {
                    (_, 0) => RowState::NoExport,
                    (0, _) => RowState::Missing,
                    (p, t) if p == t => RowState::Installed,
                    (p, t) => RowState::Partial { present: p, total: t },
                };
                let mut licences: Vec<&str> = vec![];
                for m in &row.files {
                    row.size += m.size;
                    if !licences.contains(&m.licence.as_str()) && !m.licence.is_empty() {
                        licences.push(&m.licence);
                    }
                    if !m.present {
                        row.missing_size += m.size;
                        row.missing.push(m.id.clone());
                    }
                }
                row.licence = licences.join(", ");
                row.downloadable = !row.missing.is_empty() && row.files.iter().filter(|m| !m.present).all(|m| m.downloadable);
                // The worker's live list, not the flag of the last check (it goes stale at once).
                row.loaded = row.files.iter().any(|m| loaded.contains(&m.id));
                // The worker's word on which files have no source.
                let manual: Vec<&ModelStatus> = row.files.iter().filter(|m| !m.present && m.manual).collect();
                row.manual = !manual.is_empty();
                row.manual_files = manual.iter().map(|m| m.file.clone()).collect();
                if row.fused {
                    (row.state, row.missing, row.missing_size, row.downloadable, row.manual, row.manual_files) =
                        (RowState::Installed, vec![], 0, false, false, vec![]);
                }
            }
            out.push(row);
        }
    }
    out
}

/// The models the files on disk (the quick look) or the worker's `check` say are
/// installed: the footage processor forgets those it found missing
/// (`effectcraft_aibridge::process::models_found`), so a model copied in by hand works once the
/// panel looked (opening it, its refresh every few seconds, Check models) without a Restart.
pub fn installed_models(reply: Option<&CheckReply>, disk: &OnDisk) -> Vec<String> {
    let mut out: Vec<String> = disk.interp.iter().chain(&disk.upscale).chain(&disk.restore).cloned().collect();
    if reply.is_some() {
        out.extend(rows(reply, &OnDisk::default(), &[]).into_iter().filter(|r| r.state == RowState::Installed).map(|r| r.method.to_string()));
    }
    out
}

/// The models of `now` that the last look (`before`) didn't find: only a model that
/// appeared is handed over, so a quick look that disagrees with the worker (it says missing what
/// the files say is there) doesn't make its step ask the worker again at every rescan.
pub fn newly(before: &[String], now: Vec<String>) -> Vec<String> {
    now.into_iter().filter(|m| !before.contains(m)).collect()
}

/// One file of a running download.
struct Item {
    id: String,
    job: Option<MlJob>,
    done: u64,
    total: u64,
    outcome: Option<Outcome>,
}

#[derive(Clone, Debug, PartialEq)]
enum Outcome {
    Done,
    Failed(String),
    Cancelled,
}

/// The downloads of one model (its missing files, queued in the worker at once).
struct Run {
    method: &'static str,
    items: Vec<Item>,
}

impl Run {
    fn finished(&self) -> bool {
        self.items.iter().all(|i| i.outcome.is_some())
    }

    fn progress(&self) -> (u64, u64) {
        self.items.iter().fold((0, 0), |(d, t), i| if i.outcome == Some(Outcome::Done) { (d + i.total, t + i.total) } else { (d + i.done, t + i.total) })
    }
}

/// What the panel keeps between frames.
#[derive(Default)]
struct State {
    reply: Option<CheckReply>,
    /// The host the reply came from (a reinstalled host starts over; a `Weak` keeps the address
    /// from being reused) and the worker process it was asked of (a new worker is asked again).
    host: std::sync::Weak<MlHost>,
    checked_pid: Option<u32>,
    check: Option<MlJob>,
    /// A new `check` is wanted (a download ended).
    recheck: bool,
    runs: Vec<Run>,
    /// The last result worth saying, and whether it is an error.
    note: Option<(String, bool)>,
    /// Why a model's last download failed.
    failures: Vec<(&'static str, String)>,
    disk: Option<(Instant, OnDisk)>,
    /// The background Free GPU Memory task (`task:<n>`) not answered yet.
    freeing: Option<String>,
    /// The AI add-ons' generation last seen (an install or removal looks again).
    generation: u64,
}

type Shared = Arc<Mutex<State>>;

fn state_id() -> egui::Id {
    egui::Id::unique("ai-panel-models")
}

fn lock(s: &Shared) -> std::sync::MutexGuard<'_, State> {
    match s.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// The panel's view of the frame engine for this frame: the host, its status (read once), the
/// polled `hello` and the shared state. Built by [`Models::begin`], which also polls the jobs.
pub struct Models {
    shared: Shared,
    host: Option<Arc<MlHost>>,
    status: Option<WorkerStatus>,
    hello: Option<HelloReply>,
}

impl Models {
    /// Poll the panel's jobs, ask for what is wanted next (the first `check`, a `check` after a
    /// download) and read the worker's state. Never waits.
    pub fn begin(ui: &Ui) -> Models {
        let shared: Shared = ui.data_mut(|d| d.get_temp(state_id())).unwrap_or_default();
        ui.data_mut(|d| d.insert_temp(state_id(), shared.clone()));
        let host = MlHost::global();
        let status = host.as_ref().map(|h| h.status());
        let hello = host.as_ref().and_then(|h| h.vitals(VITALS_EVERY)).or_else(|| status.as_ref().and_then(|s| s.hello.clone()));
        // An AI add-on installed or removed: the files on disk and the worker are asked again.
        let generation = crate::panels::addons::generation(ui.ctx());
        {
            let mut st = lock(&shared);
            if st.generation != generation {
                st.generation = generation;
                st.disk = None;
                st.recheck |= st.reply.is_some();
            }
        }
        let m = Models { shared, host, status, hello };
        m.poll(ui.ctx(), false);
        m
    }

    /// Every frame, whether the panel is shown or not: finish the panel's
    /// jobs (a model check, downloads, an unload) while another panel is in front or the window
    /// is closed. A job nobody polls holds on to the worker, so an unpolled finished one kept a
    /// worker that idled out running (with its video memory) until the panel was opened again.
    pub fn background(ctx: &egui::Context) {
        let Some(shared) = ctx.data_mut(|d| d.get_temp::<Shared>(state_id())) else { return };
        {
            let st = lock(&shared);
            if st.check.is_none() && st.runs.is_empty() {
                return;
            }
        }
        let host = MlHost::global();
        let status = host.as_ref().map(|h| h.status());
        Models { shared, host, status, hello: None }.poll(ctx, true);
    }

    fn ready(&self) -> bool {
        self.status.as_ref().is_some_and(|s| s.state == WorkerState::Ready)
    }

    /// Why nothing can be asked of the worker (`None`: it can be).
    fn unavailable(&self) -> Option<String> {
        match (&self.host, &self.status) {
            (None, _) => Some("The AI runtime is not initialised in this session.".into()),
            (_, Some(s)) => match &s.state {
                WorkerState::Unavailable(m) => Some(m.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    fn poll(&self, ctx: &egui::Context, background: bool) {
        let Some(host) = self.host.clone() else { return };
        let mut st = lock(&self.shared);
        let this = Arc::downgrade(&host);
        if !st.host.ptr_eq(&this) {
            *st = State { host: this, ..State::default() };
        }
        // The check.
        if let Some(job) = st.check.as_mut() {
            let mut finished = false;
            let mut reply = None;
            let mut error = None;
            for e in job.poll() {
                match e {
                    Event::Done(d) => {
                        finished = true;
                        match d.decode::<CheckReply>() {
                            Ok(r) => reply = Some(r),
                            Err(e) => error = Some(format!("unexpected answer from the frame engine: {e}")),
                        }
                    }
                    Event::Error(f) => {
                        finished = true;
                        error = Some(f.error);
                    }
                    Event::Cancelled(_) => finished = true,
                    _ => {}
                }
            }
            if finished {
                st.check = None;
                if reply.is_some() {
                    let before = installed_models(st.reply.as_ref(), &OnDisk::default());
                    st.reply = reply;
                    // The Auto model choices follow what is installed.
                    effectcraft_aibridge::defaults::refresh();
                    // And the models found missing that the worker now has.
                    effectcraft_aibridge::process::models_found(&newly(&before, installed_models(st.reply.as_ref(), &OnDisk::default())));
                }
                if let Some(e) = error {
                    st.note = Some((format!("Couldn't check the models: {e}"), true));
                }
            }
        }
        // The downloads.
        let mut ended: Vec<(&'static str, bool)> = vec![];
        for run in st.runs.iter_mut() {
            for item in run.items.iter_mut().filter(|i| i.outcome.is_none()) {
                let Some(job) = item.job.as_mut() else { continue };
                for e in job.poll() {
                    match e {
                        Event::Progress(p) => {
                            if let (Some(b), Some(t)) = (p.bytes, p.total) {
                                item.done = b;
                                item.total = t;
                            }
                        }
                        Event::Done(_) => item.outcome = Some(Outcome::Done),
                        Event::Error(f) => item.outcome = Some(Outcome::Failed(f.error)),
                        Event::Cancelled(_) => item.outcome = Some(Outcome::Cancelled),
                        _ => {}
                    }
                }
                if item.outcome.is_some() {
                    item.job = None;
                }
            }
            if run.finished() {
                ended.push((run.method, run.items.iter().all(|i| i.outcome == Some(Outcome::Done))));
            }
        }
        if !ended.is_empty() {
            let mut restart = false;
            for (method, ok) in &ended {
                let Some(at) = st.runs.iter().position(|r| r.method == *method && r.finished()) else { continue };
                let run = st.runs.remove(at);
                let failed: Vec<String> = run
                    .items
                    .iter()
                    .filter_map(|i| match &i.outcome {
                        Some(Outcome::Failed(e)) => Some(format!("{}: {e}", i.id)),
                        _ => None,
                    })
                    .collect();
                st.failures.retain(|(m, _)| m != method);
                if !failed.is_empty() {
                    st.failures.push((method, failed.join("; ")));
                }
                if *ok {
                    st.note = Some((
                        format!("Downloaded {}.", Family::ALL.iter().find(|f| f.methods().contains(method)).map_or((*method).to_string(), |f| f.label(method))),
                        false,
                    ));
                    restart = true;
                }
            }
            st.recheck = true;
            drop(st);
            // The Auto model choices follow what is installed.
            effectcraft_aibridge::defaults::refresh();
            // The footage processor forgets the models it found missing (else their
            // steps fell back until a Restart), so pictures drawn without them are drawn again.
            if restart {
                effectcraft_aibridge::process::models_installed();
            }
            // A frame engine that stopped for a missing export starts over with the new file.
            if restart && matches!(effectcraft_aibridge::status().state, effectcraft_aibridge::State::Error(_)) {
                effectcraft_aibridge::install(effectcraft_aibridge::settings().unwrap_or_default());
            }
            st = lock(&self.shared);
        }
        // The next check: the first one on a running worker, or after a download.
        let pid = self.status.as_ref().filter(|s| s.state == WorkerState::Ready).and_then(|s| s.pid);
        // (A panel that isn't shown asks for nothing: the next time it is, it checks.)
        let want = !background && st.check.is_none() && ((st.recheck && st.runs.is_empty()) || pid.is_some_and(|p| st.checked_pid != Some(p)));
        if want {
            match host.submit(&Command::Check(CheckParams::default())) {
                Ok(job) => {
                    st.check = Some(job);
                    st.recheck = false;
                    st.checked_pid = pid.or(st.checked_pid);
                }
                Err(e) => {
                    st.recheck = false;
                    st.note = Some((format!("Couldn't check the models: {e}"), true));
                }
            }
        }
        if st.check.is_some() || !st.runs.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(150));
        }
    }

    /// The quick look at the files (cached for [`LOCAL_TTL`]).
    fn on_disk(&self, st: &mut State) -> OnDisk {
        if let Some((at, d)) = &st.disk
            && at.elapsed() < LOCAL_TTL
        {
            return d.clone();
        }
        let before = st.disk.as_ref().map(|(_, d)| installed_models(None, d)).unwrap_or_default();
        let d = self.host.as_ref().map(|h| OnDisk::read(h.runtime())).unwrap_or_default();
        st.disk = Some((Instant::now(), d.clone()));
        // A model copied in by hand is no longer missing once the panel looked.
        effectcraft_aibridge::process::models_found(&newly(&before, installed_models(None, &d)));
        d
    }

    /// The interpolation models with an export on disk (the quick look, reused for a few seconds).
    pub fn interp_installed(&self) -> Vec<String> {
        let mut st = lock(&self.shared);
        self.on_disk(&mut st).interp
    }

    /// The interpolation models with an ensemble export the worker can run (without
    /// one, Ensemble runs the plain export).
    pub fn interp_ensemble_installed(&self) -> Vec<String> {
        let mut st = lock(&self.shared);
        self.on_disk(&mut st).interp_ensemble
    }

    /// The model table with its Check models button.
    pub fn table(&self, app: &mut EffectcraftApp, ui: &mut Ui) {
        let t = app.tokens;
        let small = |s: &str, c: Color32| RichText::new(s).size(11.5).color(c);
        let unavailable = self.unavailable();
        let loaded = self.hello.as_ref().map(|h| h.loaded.clone()).unwrap_or_default();
        let (rows, checking, note, failures, runs, asked, mirror) = {
            let mut st = lock(&self.shared);
            let disk = self.on_disk(&mut st);
            let rows = rows(st.reply.as_ref(), &disk, &loaded);
            let runs: Vec<(&'static str, (u64, u64))> = st.runs.iter().map(|r| (r.method, r.progress())).collect();
            let mirror = st.reply.as_ref().map(|r| r.mirror).or_else(|| self.host.as_ref().map(|h| h.runtime().weights_mirror.is_some())).unwrap_or(false);
            (rows, st.check.is_some(), st.note.clone(), st.failures.clone(), runs, st.reply.is_some(), mirror)
        };
        let mut acts: Vec<Act> = vec![];
        // The usual downloads are the add-ons above; this table is the expert view.
        ui.label(small("The everyday AI downloads are the add-ons above; this is every model file.", t.text_dim));
        ui.horizontal_wrapped(|ui| {
            let r = ui
                .add_enabled(!checking && unavailable.is_none(), egui::Button::new(if checking { "Checking…" } else { "Check models" }))
                .on_hover_text("Ask the frame engine which models it has, with their sizes and licences (starts it if it isn't running)")
                .on_disabled_hover_text(unavailable.clone().unwrap_or_else(|| "Checking…".into()));
            app.auto.add("aiModels.check", r.rect, "Check models");
            if r.clicked() {
                acts.push(Act::Check);
            }
        });
        let line = if asked {
            if mirror { "Models checked: missing models can be downloaded." } else { "Models checked: models marked Not available can't be downloaded here." }
        } else if self.ready() {
            "Asking the frame engine…"
        } else {
            "Showing the files on disk. Check models asks the frame engine for sizes, licences and downloads."
        };
        let r = ui.label(small(line, t.text_dim));
        app.auto.add("aiModels.status", r.rect, line);
        if let Some((msg, err)) = &note {
            let r = ui.label(small(msg, if *err { t.danger } else { t.text_dim }));
            app.auto.add("aiModels.note", r.rect, msg);
        }
        let view = View { t, unavailable: unavailable.as_deref(), asked, runs: &runs, failures: &failures, rt: self.host.as_ref().map(|h| h.runtime()) };
        for family in Family::ALL {
            ui.add_space(6.0);
            ui.label(RichText::new(family.title()).strong());
            // Models with something to say come first; the rest (nothing registered, or not
            // installed before the worker was asked) wait in a folded list.
            let (shown, folded): (Vec<&Row>, Vec<&Row>) =
                rows.iter().filter(|r| r.family == family).partition(|r| !matches!(r.state, RowState::NoExport | RowState::OnDisk(false)));
            for row in shown {
                draw_row(app, ui, row, &view, &mut acts);
            }
            if !folded.is_empty() {
                let what = if asked { "without an export" } else { "not installed" };
                let text = format!("{} more {what}", folded.len());
                let c = egui::CollapsingHeader::new(RichText::new(&text).size(11.5).color(t.text_dim))
                    .id_salt(("ai-models-folded", family.title()))
                    .default_open(false)
                    .show(ui, |ui| {
                        for row in folded {
                            draw_folded_row(app, ui, row, &view, &mut acts);
                        }
                    });
                app.auto.add(&format!("aiModels.more.{}", family.title().to_lowercase()), c.header_response.rect, &text);
            }
        }
        self.apply(acts, &rows);
    }

    fn apply(&self, acts: Vec<Act>, rows: &[Row]) {
        let Some(host) = self.host.clone() else { return };
        let mut st = lock(&self.shared);
        for act in acts {
            match act {
                Act::Check => {
                    if st.check.is_none() {
                        match host.submit(&Command::Check(CheckParams::default())) {
                            Ok(job) => {
                                st.check = Some(job);
                                st.note = None;
                                // The worker this check started (the status read at the start of
                                // the frame predates it): else its answer was followed by a second, automatic check.
                                st.checked_pid = host.status().pid.or(st.checked_pid);
                            }
                            Err(e) => st.note = Some((format!("Couldn't start the frame engine: {e}"), true)),
                        }
                    }
                }
                Act::Download(method) => {
                    let Some(row) = rows.iter().find(|r| r.method == method) else { continue };
                    if st.runs.iter().any(|r| r.method == method) {
                        continue;
                    }
                    st.failures.retain(|(m, _)| *m != method);
                    let mut items = vec![];
                    for id in &row.missing {
                        let total = row.files.iter().find(|f| &f.id == id).map_or(0, |f| f.size);
                        match host.submit(&Command::Download(DownloadParams { model: id.clone(), mirror: None })) {
                            Ok(job) => items.push(Item { id: id.clone(), job: Some(job), done: 0, total, outcome: None }),
                            Err(e) => {
                                items.push(Item { id: id.clone(), job: None, done: 0, total, outcome: Some(Outcome::Failed(e.to_string())) });
                            }
                        }
                    }
                    if !items.is_empty() {
                        st.note = None;
                        st.runs.push(Run { method, items });
                    }
                }
                Act::Cancel(method) => {
                    if let Some(run) = st.runs.iter().find(|r| r.method == method) {
                        for i in run.items.iter().filter(|i| i.outcome.is_none()) {
                            if let Some(j) = &i.job {
                                j.cancel();
                            }
                        }
                    }
                }
            }
        }
    }

    /// The memory meter: video memory in use, the models loaded in the worker, Free GPU Memory.
    pub fn memory(&self, app: &mut EffectcraftApp, ui: &mut Ui) {
        let t = app.tokens;
        let small = |s: &str, c: Color32| RichText::new(s).size(11.5).color(c);
        let running = self.status.as_ref().is_some_and(|s| matches!(s.state, WorkerState::Ready | WorkerState::Starting));
        let live = self.hello.as_ref().filter(|_| running);
        match live.map(|h| (h, h.vram)) {
            Some((_, Some(v))) => {
                let used = v.total.saturating_sub(v.free);
                let f = if v.total > 0 { used as f32 / v.total as f32 } else { 0.0 };
                let text = format!("{} of {} in use", gb(used), gb(v.total));
                let r = ui
                    .add(egui::ProgressBar::new(f.clamp(0.0, 1.0)).desired_width(ui.available_width().min(320.0)).text(RichText::new(&text).size(11.0)))
                    .on_hover_text("Video memory in use on the GPU by every program, not only the frame engine");
                app.auto.add("aiMemory.meter", r.rect, &text);
            }
            other => {
                let why = match other {
                    Some((h, None)) => format!("not reported ({})", h.device),
                    _ if running => "waiting for the frame engine…".to_string(),
                    _ => "not running (the frame engine starts with the first AI task)".to_string(),
                };
                let r = ui.label(small(&format!("Video memory: {why}"), t.text_dim));
                app.auto.add("aiMemory.meter", r.rect, &why);
            }
        }
        let loaded = self.hello.as_ref().filter(|_| running).map(|h| h.loaded.clone()).unwrap_or_default();
        let line = if loaded.is_empty() { "No model loaded".to_string() } else { format!("Loaded: {}", loaded.join(", ")) };
        let r = ui.label(small(&line, t.text_dim));
        app.auto.add("aiMemory.loaded", r.rect, &line);
        // Models the worker unloaded to keep video memory free.
        if let Some(h) = live.filter(|h| h.evictions > 0) {
            let line = format!("Unloaded {} model{} to keep video memory free", h.evictions, if h.evictions == 1 { "" } else { "s" });
            let mut r = ui.label(small(&line, t.text_dim));
            if let Some(last) = &h.last_eviction {
                r = r.on_hover_text(format!("Last: {last}"));
            }
            app.auto.add("aiMemory.evictions", r.rect, &line);
        }
        // The reserve and why, the measured costs, the last retry, spills.
        memory_plan(app, ui);
        // The unload runs in a background task (the worker's `unload` can
        // wait seconds on the device); its answer shows here on a later frame.
        let freeing = self.free_answer(app);
        let label = if freeing { "Freeing…" } else { "Free GPU Memory" };
        let r = ui
            .add_enabled(self.ready() && !freeing, egui::Button::new(label))
            .on_hover_text("Unload every model the frame engine holds (frame models and speech models); they load again when needed")
            .on_disabled_hover_text(if freeing { "Unloading…" } else { "The frame engine isn't running" });
        app.auto.add("aiMemory.free", r.rect, label);
        if r.clicked() {
            // The command agents and the palette run (`wait: false` from the UI).
            match crate::menus::invoke(app, ui.ctx(), "ai.freeGpuMemory", serde_json::json!({})) {
                Ok(v) => lock(&self.shared).freeing = v.get("job").and_then(|j| j.as_str()).map(str::to_string),
                Err(e) => lock(&self.shared).note = Some((format!("Couldn't free the video memory: {e}"), true)),
            }
            ui.ctx().request_repaint();
        }
        // D — the memory meter is on its own tab: Free GPU Memory's answer shows here too.
        let note = lock(&self.shared).note.clone();
        if let Some((msg, err)) = &note {
            let r = ui.label(small(msg, if *err { t.danger } else { t.text_dim }));
            app.auto.add("aiModels.note", r.rect, msg);
        }
    }
}

impl Models {
    /// Whether the background Free GPU Memory task still runs; once it ended,
    /// its answer goes to the note line (and the meter is asked again at once).
    fn free_answer(&self, app: &EffectcraftApp) -> bool {
        let Some(id) = lock(&self.shared).freeing.clone() else { return false };
        if app.session.tasks.iter().any(|t| format!("task:{}", t.id) == id) {
            return true;
        }
        let note = match app.session.job_log.iter().rev().find(|r| r.id == id) {
            Some(r) if r.status == "done" => Some((effectcraft_engine::commands::ai_queue::free_note(&r.result), false)),
            Some(r) => Some((format!("Couldn't free the video memory: {}", if r.message.is_empty() { &r.status } else { &r.message }), true)),
            // Dropped unfinished (a new project): nothing to say.
            None => None,
        };
        let mut st = lock(&self.shared);
        st.freeing = None;
        if note.is_some() {
            st.note = note;
        }
        drop(st);
        if let Some(h) = &self.host {
            h.vitals(Duration::ZERO);
        }
        false
    }
}

/// The worker's memory plan under the meter: the overcommit warning
/// (`aiMemory.spill`), the reserve and why (`aiMemory.reserve`), the last out-of-memory retry
/// (`aiMemory.oomRetry`) and the measured costs, collapsed (`aiMemory.costs`, rows
/// `aiMemory.costs.row.<n>` from 1). Read through the worker info's quiet poll
/// (`WorkerInfo::memory_view`, re-asked at most once a second); nothing while no worker runs.
fn memory_plan(app: &mut EffectcraftApp, ui: &mut Ui) {
    // The hardware allowance in effect (whether or not a worker runs).
    let line = allowance_line(&app.session.hardware.current());
    let r = ui.label(RichText::new(&line).size(11.5).color(app.tokens.text_dim)).on_hover_text(
        "Settings ▸ Memory & CPU ▸ Hardware Allowance: how much of this machine's RAM, video memory, GPU time and CPU cores Hollistic and its AI models may use",
    );
    app.auto.add("aiMemory.allowance", r.rect, &line);
    let Some(v) = effectcraft_engine::render::ai::worker_info().and_then(|w| w.memory_view()) else { return };
    if !v.running || v.unsupported {
        return;
    }
    let t = app.tokens;
    let small = |s: &str, c: Color32| RichText::new(s).size(11.5).color(c);
    if let Some(spill) = &v.spill {
        let r = ui.label(small(&format!("⚠ {spill}"), t.danger)).on_hover_text(
            "A model ran several times slower than usual while little video memory was free: the GPU is moving memory to system RAM. \
             The frame engine unloaded its idle models; closing other GPU programs or lowering the comp's preview resolution helps.",
        );
        app.auto.add("aiMemory.spill", r.rect, spill);
    }
    // What the worker sized itself by, and the setting it follows.
    if let Some(line) = profile_line(&v) {
        let r = ui.label(small(&line, t.text_dim)).on_hover_text(
            "The AI features size their memory use from this machine (budget, tile and batch sizes, models kept loaded). \
             Settings ▸ Memory & CPU ▸ Hardware Allowance can cap them.",
        );
        app.auto.add("aiMemory.profile", r.rect, &line);
    }
    // The last job that planned more than the whole AI budget.
    if let Some(line) = over_budget_line(&v) {
        let r = ui.label(small(&format!("⚠ {line}"), t.danger)).on_hover_text(
            "On this machine the AI budget is small: that job may run slowly or run out of memory.              Closing other GPU programs, or a larger Settings ▸ Memory & CPU ▸ Hardware Allowance, gives it more room.",
        );
        app.auto.add("aiMemory.overBudget", r.rect, &line);
    }
    if let Some(reserve) = v.reserve {
        let line = match &v.reserve_why {
            Some(why) => format!("Reserve: {} ({why})", gb(reserve)),
            None => format!("Reserve: {}", gb(reserve)),
        };
        let r = ui.label(small(&line, t.text_dim)).on_hover_text(
            "Video memory the frame engine keeps free for the editor and other programs: what the budget leaves, \
             or more while the editor used more in the last 10 minutes",
        );
        app.auto.add("aiMemory.reserve", r.rect, &line);
    }
    // What the worker keeps loaded for a feature in use, and who pins it.
    let line = pins_line(&v);
    let r = ui.label(small(&line, t.text_dim)).on_hover_text(
        "Models kept loaded for a feature in use: another AI job never unloads them to make room, and they don't idle out. \
         Free GPU Memory still unloads them.",
    );
    app.auto.add("aiMemory.pins", r.rect, &line);
    if let Some(last) = &v.last_oom_retry {
        let line = format!("Last retry: {} at {} ({}){}", last.cmd, last.detail, ago(last.ago_secs), if last.ok { "" } else { ", failed again" });
        let what = if v.oom_retries == 1 { "1 job".to_string() } else { format!("{} jobs", v.oom_retries) };
        let r = ui.label(small(&line, t.text_dim)).on_hover_text(format!("{what} ran out of video memory and ran again in smaller pieces"));
        app.auto.add("aiMemory.oomRetry", r.rect, &line);
    }
    let rows = cost_rows(&v);
    if rows.is_empty() {
        return;
    }
    let header = format!("Measured costs ({})", rows.len());
    let resp = egui::CollapsingHeader::new(small(&header, t.text_dim)).id_salt("aiMemory.costs").default_open(false).show(ui, |ui| {
        for (i, row) in rows.iter().enumerate() {
            let r = ui.label(small(row, t.text_dim));
            app.auto.add(&format!("aiMemory.costs.row.{}", i + 1), r.rect, row);
        }
    });
    let r = resp.header_response.on_hover_text("What each model took on this GPU: its weights and, per frame size, its peak beyond them and its run time");
    app.auto.add("aiMemory.costs", r.rect, &header);
}

/// One line per model and frame size of the measured cost table (a model without
/// a measured size: one line with its weights).
fn cost_rows(v: &effectcraft_engine::render::ai::MemoryView) -> Vec<String> {
    let mut rows = Vec::new();
    for c in &v.costs {
        let weights = if c.weights > 0 { format!("weights {}", gb(c.weights)) } else { "weights not measured".to_string() };
        if c.peaks.is_empty() {
            rows.push(format!("{} · {weights} · loads in {} ms", c.id, c.load_ms));
        }
        for p in &c.peaks {
            let size = if p.bucket == "one" { "any size" } else { p.bucket.as_str() };
            let level = if p.level > 0 { format!(" · retry level {}", p.level) } else { String::new() };
            rows.push(format!("{} · {size} · {weights} · peak {} · {} ms{level}", c.id, gb(p.bytes), p.run_ms));
        }
    }
    rows
}

/// "Pinned: <model> (<reasons>), …", or "Nothing pinned".
/// `Profile: 16 GB dedicated (CUDA)` (`None` from a worker that doesn't report
/// one). the retired AI memory setting is named only while a Conservative or
/// Generous one waits to become the hardware allowance.
fn profile_line(v: &effectcraft_engine::render::ai::MemoryView) -> Option<String> {
    let label = v.profile.as_deref()?;
    Some(match v.ai_memory.as_deref() {
        Some("conservative") => format!("Profile: {label}, AI memory Conservative"),
        Some("generous") => format!("Profile: {label}, AI memory Generous"),
        _ => format!("Profile: {label}"),
    })
}

/// `Hardware allowance: Medium — 18.7 GB RAM, 11.9 GB VRAM, GPU 80 %, CPU 75 %`.
fn allowance_line(a: &effectcraft_engine::hardware::Allowance) -> String {
    format!("Hardware allowance: {}", a.summary())
}

/// `Last job was over the AI memory budget: upscale plans …` (`None`:
/// none was).
fn over_budget_line(v: &effectcraft_engine::render::ai::MemoryView) -> Option<String> {
    v.over_budget.as_deref().map(|why| format!("Last job was over the AI memory budget: {why}"))
}

fn pins_line(v: &effectcraft_engine::render::ai::MemoryView) -> String {
    if v.pins.is_empty() {
        return "Nothing pinned".to_string();
    }
    let items: Vec<String> =
        v.pins.iter().map(|p| if p.reasons.is_empty() { p.model.clone() } else { format!("{} ({})", p.model, p.reasons.join(", ")) }).collect();
    format!("Pinned: {}", items.join(", "))
}

/// `secs` ago, in words.
fn ago(secs: u64) -> String {
    match secs {
        0..60 => format!("{secs} s ago"),
        60..3600 => format!("{} min ago", secs / 60),
        _ => format!("{} h ago", secs / 3600),
    }
}

/// What the rows need to draw.
struct View<'a> {
    t: crate::theme::Tokens,
    unavailable: Option<&'a str>,
    asked: bool,
    runs: &'a [(&'static str, (u64, u64))],
    failures: &'a [(&'static str, String)],
    /// Where a model installed by hand goes.
    rt: Option<&'a Runtime>,
}

/// `right` fills the row from its right edge, `left` the rest (its text truncates).
fn two_sided(ui: &mut Ui, right: impl FnOnce(&mut Ui), left: impl FnOnce(&mut Ui)) {
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        right(ui);
        ui.with_layout(Layout::left_to_right(Align::Center), left);
    });
}

fn name_of(row: &Row) -> String {
    if row.loaded { format!("{}  (loaded)", row.label) } else { row.label.clone() }
}

/// The Download button of `row` (enabled by [`download_state`]).
fn download_button(app: &mut EffectcraftApp, ui: &mut Ui, row: &Row, v: &View, acts: &mut Vec<Act>) {
    let (enabled, why) = download_state(row, v.unavailable, v.asked, v.rt);
    let label = if row.missing_size > 0 { format!("Download ({})", size_text(row.missing_size)) } else { "Download".to_string() };
    let r = ui.add_enabled(enabled, egui::Button::new(label));
    let r = if enabled {
        r.on_hover_text(format!("Into the models folder, checked against the registry's SHA-256:\n{}", row.missing.join("\n")))
    } else {
        r.on_disabled_hover_text(why)
    };
    app.auto.add(&format!("aiModels.{}.download", row.method), r.rect, "Download");
    if r.clicked() {
        acts.push(Act::Download(row.method));
    }
}

/// A model with something to show: its name and state, then its licence and size with the
/// Download button, or the progress with Cancel.
fn draw_row(app: &mut EffectcraftApp, ui: &mut Ui, row: &Row, v: &View, acts: &mut Vec<Act>) {
    let t = v.t;
    let small = |s: &str, c: Color32| RichText::new(s).size(11.5).color(c);
    let run = v.runs.iter().find(|(m, _)| *m == row.method).map(|(_, p)| *p);
    let failure = v.failures.iter().find(|(m, _)| *m == row.method).map(|(_, e)| e.clone());
    let id = row.method;
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        let green = Color32::from_rgb(92, 184, 92);
        let (text, color, hover) = match &row.state {
            _ if run.is_some() => ("downloading".to_string(), t.text, String::new()),
            RowState::Installed | RowState::OnDisk(true) => {
                if row.fused {
                    ("✓ installed · fused export: any Detail".into(), green, "fused export installed: any Detail".into())
                } else {
                    ("✓ installed".into(), green, String::new())
                }
            }
            RowState::Partial { present, total } => ("partly installed".into(), t.warning, format!("{present} of {total} files are installed")),
            RowState::Missing | RowState::OnDisk(false) => ("missing".into(), t.text_dim, String::new()),
            RowState::NoExport => ("not in the registry".into(), t.text_faint, String::new()),
        };
        two_sided(
            ui,
            |ui| {
                let r = ui.label(small(&text, color));
                let r = if hover.is_empty() { r } else { r.on_hover_text(hover.clone()) };
                app.auto.add(&format!("aiModels.{id}.state"), r.rect, &text);
            },
            |ui| {
                let r = ui.add(egui::Label::new(name_of(row)).truncate());
                r.on_hover_text(&row.label);
            },
        );
    });
    ui.horizontal(|ui| {
        if let Some((done, total)) = run {
            two_sided(
                ui,
                |ui| {
                    let r = ui.small_button("Cancel");
                    app.auto.add(&format!("aiModels.{id}.cancel"), r.rect, "Cancel download");
                    if r.clicked() {
                        acts.push(Act::Cancel(row.method));
                    }
                },
                |ui| {
                    let f = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                    let text = format!("{} of {}", size_text(done), size_text(total));
                    ui.add(
                        egui::ProgressBar::new(f.clamp(0.0, 1.0))
                            .desired_width(ui.available_width().max(60.0))
                            .desired_height(12.0)
                            .text(RichText::new(text).size(10.0)),
                    );
                },
            );
        } else {
            let installed = matches!(row.state, RowState::Installed | RowState::OnDisk(true));
            let detail = [row.licence.clone(), if row.size > 0 { size_text(row.size) } else { String::new() }]
                .iter()
                .filter(|s| !s.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join(" · ");
            two_sided(
                ui,
                |ui| {
                    if !installed && !addon_button(app, ui, row) {
                        download_button(app, ui, row, v, acts);
                    }
                },
                |ui| {
                    ui.add(egui::Label::new(small(&detail, t.text_faint)).truncate());
                },
            );
        }
    });
    if let Some(e) = failure {
        let text = format!("failed: {e}");
        let r = ui.add(egui::Label::new(small(&text, t.danger)));
        app.auto.add(&format!("aiModels.{id}.failure"), r.rect, &text);
    }
}

/// A model nothing is known to be installed for, in the folded list: its name and Download
/// (off, with the way out in its hover text).
fn draw_folded_row(app: &mut EffectcraftApp, ui: &mut Ui, row: &Row, v: &View, acts: &mut Vec<Act>) {
    ui.horizontal(|ui| {
        two_sided(
            ui,
            |ui| {
                if !addon_button(app, ui, row) {
                    download_button(app, ui, row, v, acts);
                }
            },
            |ui| {
                ui.add(egui::Label::new(name_of(row)).truncate());
            },
        );
    });
}

enum Act {
    Check,
    Download(&'static str),
    Cancel(&'static str),
}

/// Whether Download is enabled for `row`, and if not what the hover text says. a
/// model without any download source says where its files go (`rt`'s frame weights folder).
fn download_state(row: &Row, unavailable: Option<&str>, asked: bool, rt: Option<&Runtime>) -> (bool, String) {
    if row.manual {
        let files: Vec<&str> = row.manual_files.iter().map(String::as_str).collect();
        // Voice Isolation's files go under the models folder itself.
        let paths = if row.family == Family::Audio { models_paths(rt, &files) } else { crate::panels::auto_choice::manual_paths(rt, &files) };
        return (false, crate::panels::auto_choice::manual_hint(&paths));
    }
    if let Some(u) = unavailable {
        return (false, u.to_string());
    }
    match row.state {
        RowState::NoExport => (false, NO_EXPORT_HINT.into()),
        RowState::OnDisk(_) => (false, "Check models first: the frame engine knows where each model comes from.".into()),
        _ if !asked => (false, "Check models first.".into()),
        _ if !row.downloadable => (false, not_available(row, rt)),
        _ => (true, String::new()),
    }
}

/// [`MIRROR_HINT`] and where an expert can place the missing files.
fn not_available(row: &Row, rt: Option<&Runtime>) -> String {
    let files: Vec<&str> = row.files.iter().filter(|m| !m.present).map(|m| m.file.as_str()).collect();
    if files.is_empty() {
        return MIRROR_HINT.into();
    }
    let paths = if row.family == Family::Audio { models_paths(rt, &files) } else { crate::panels::auto_choice::manual_paths(rt, &files) };
    format!("{MIRROR_HINT} An expert can place the file at {}", paths.join(", "))
}

/// The AI add-on whose files are this row's (it downloads them: one download path).
fn addon_of(row: &Row) -> Option<&'static str> {
    effectcraft_components::CATALOG
        .iter()
        .find(|c| c.all_files().iter().any(|f| f.registry == effectcraft_components::catalog::Registry::Worker && row.family.owns(row.method, f.id)))
        .map(|c| c.id)
}

/// A row of an AI add-on gets the add-on's button (nothing once installed); `false`: it
/// isn't one, or there is no download manager here.
fn addon_button(app: &mut EffectcraftApp, ui: &mut Ui, row: &Row) -> bool {
    let Some(id) = addon_of(row) else { return false };
    match crate::panels::addons::ready_now(id) {
        None => false,
        Some(true) => true,
        Some(false) => {
            crate::panels::addons::mini(app, ui, id, "aiModels");
            true
        }
    }
}

/// Where files relative to the models folder (`runtime.json`'s `modelsDir`) go.
fn models_paths(rt: Option<&Runtime>, files: &[&str]) -> Vec<String> {
    let folder = rt.and_then(|rt| rt.models_dir.clone());
    files
        .iter()
        .map(|f| match &folder {
            Some(d) => f.split('/').fold(d.clone(), |p, c| p.join(c)).display().to_string(),
            None => format!("<models folder>\\{}", f.replace('/', "\\")),
        })
        .collect()
}

/// Bytes as "3.9 GB" / "640 MB".
fn size_text(bytes: u64) -> String {
    if bytes >= 1_000_000_000 { format!("{:.1} GB", bytes as f64 / 1e9) } else { format!("{:.0} MB", (bytes as f64 / 1e6).max(1.0)) }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_ml_protocol::ModelKind;

    fn file(id: &str, present: bool, downloadable: bool) -> ModelStatus {
        ModelStatus {
            id: id.into(),
            file: format!("{id}.onnx"),
            kind: ModelKind::Onnx,
            licence: "MIT".into(),
            size: 1_000_000,
            present,
            path: None,
            verified: None,
            downloadable,
            loaded: false,
            manual: false,
            sha256: String::new(),
            frame_weights: false,
        }
    }

    fn row<'a>(rows: &'a [Row], method: &str) -> &'a Row {
        rows.iter().find(|r| r.method == method).unwrap_or_else(|| panic!("no row {method}"))
    }

    /// What the panel's look at the disk and the worker's `check` hand the footage
    /// processor as installed (it forgets those it found missing): every family's files on disk,
    /// and the rows the check says are installed; of them only what appeared since the panel's
    /// last look.
    #[test]
    fn the_installed_models_come_from_the_disk_and_the_check() {
        assert!(installed_models(None, &OnDisk::default()).is_empty());
        let disk = OnDisk { upscale: vec!["compact".into()], restore: vec!["scunet".into()], ..OnDisk::default() };
        assert_eq!(installed_models(None, &disk), ["compact", "scunet"]);
        let found = installed_models(None, &OnDisk { upscale: vec!["compact".into()], ..OnDisk::default() });
        // Only what appeared since the last look is handed over.
        assert_eq!(newly(&found, installed_models(None, &disk)), ["scunet"]);
        assert!(newly(&found, found.clone()).is_empty(), "a rescan finding the same: nothing");
    }

    /// One cost row per model and size (a model without sizes: one with its
    /// weights), the retry level when there is one; ages in words.
    #[test]
    fn cost_rows_name_model_size_weights_peak_and_time() {
        use effectcraft_engine::render::ai::{MemoryCost, MemoryPeak, MemoryView};
        let v = MemoryView {
            costs: vec![
                MemoryCost {
                    id: "compact-fp16".into(),
                    weights: 100_000_000,
                    peaks: vec![
                        MemoryPeak { bucket: "1080p".into(), bytes: 1_200_000_000, run_ms: 40, runs: 9, level: 0 },
                        MemoryPeak { bucket: "2160p".into(), bytes: 2_100_000_000, run_ms: 412, runs: 3, level: 2 },
                    ],
                    ..MemoryCost::default()
                },
                MemoryCost { id: "whisper".into(), weights: 1_600_000_000, load_ms: 2_300, ..MemoryCost::default() },
                MemoryCost { id: "mms".into(), peaks: vec![MemoryPeak { bucket: "one".into(), ..MemoryPeak::default() }], ..MemoryCost::default() },
            ],
            ..MemoryView::default()
        };
        assert_eq!(
            cost_rows(&v),
            [
                "compact-fp16 · 1080p · weights 0.1 GB · peak 1.2 GB · 40 ms",
                "compact-fp16 · 2160p · weights 0.1 GB · peak 2.1 GB · 412 ms · retry level 2",
                "whisper · weights 1.6 GB · loads in 2300 ms",
                "mms · any size · weights not measured · peak 0.0 GB · 0 ms",
            ]
        );
        assert_eq!((ago(5), ago(125), ago(7300)), ("5 s ago".to_string(), "2 min ago".to_string(), "2 h ago".to_string()));
    }

    /// The pinned models with their reasons, or "Nothing pinned".
    #[test]
    fn the_pins_line_names_models_and_who_pins_them() {
        use effectcraft_engine::render::ai::{MemoryView, PinView};
        assert_eq!(pins_line(&MemoryView::default()), "Nothing pinned");
        let v = MemoryView {
            pins: vec![
                PinView { model: "mms-fa".into(), reasons: vec!["Auto Captions".into()] },
                PinView { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Auto Captions".into(), "Speech Studio".into()] },
                PinView { model: "x".into(), reasons: vec![] },
            ],
            ..MemoryView::default()
        };
        assert_eq!(pins_line(&v), "Pinned: mms-fa (Auto Captions), qwen3-tts-1.7b-base (Auto Captions, Speech Studio), x");
    }

    /// The over-budget line names the job; none while none was over.
    #[test]
    fn the_over_budget_line_names_the_job() {
        use effectcraft_engine::render::ai::MemoryView;
        assert_eq!(over_budget_line(&MemoryView::default()), None);
        let v = MemoryView { over_budget: Some("upscale plans 5.2 GB but this machine's AI budget is 3.2 GB".into()), ..MemoryView::default() };
        assert_eq!(
            over_budget_line(&v).as_deref(),
            Some("Last job was over the AI memory budget: upscale plans 5.2 GB but this machine's AI budget is 3.2 GB")
        );
    }

    /// The profile line names the machine and the setting; none from an older worker.
    #[test]
    fn the_profile_line_names_the_machine_and_the_setting() {
        use effectcraft_engine::render::ai::MemoryView;
        assert_eq!(profile_line(&MemoryView::default()), None);
        let v = MemoryView { profile: Some("16 GB dedicated (CUDA)".into()), ai_memory: Some("automatic".into()), ..MemoryView::default() };
        assert_eq!(profile_line(&v).as_deref(), Some("Profile: 16 GB dedicated (CUDA)"));
        let v = MemoryView { profile: Some("integrated graphics, AI on the CPU (16 GB RAM)".into()), ai_memory: Some("conservative".into()), ..v };
        assert_eq!(profile_line(&v).as_deref(), Some("Profile: integrated graphics, AI on the CPU (16 GB RAM), AI memory Conservative"));
        // And the hardware allowance's own line.
        use effectcraft_engine::hardware::{Allowance, Preset};
        assert_eq!(allowance_line(&Allowance::default()), "Hardware allowance: Automatic — Hollistic sizes itself; no GPU or CPU limit");
        let medium = Allowance {
            preset: Preset::Medium,
            ram: Some(19 << 30),
            vram: Some(12 << 30),
            vram_permille: None,
            vram_limited: true,
            gpu_percent: 80,
            cpu_percent: 75,
            editor_elsewhere: false,
        };
        assert_eq!(allowance_line(&medium), "Hardware allowance: Medium — 19 GB RAM, 12 GB VRAM, GPU 80 %, CPU 75 %");
    }

    /// Export ids belong to the longest method that spells them: `rife4.22-lite-fp16` is not RIFE 4.22's.
    #[test]
    fn export_ids_belong_to_one_method() {
        for id in ["rife4.22-fp16", "rife4.22-fp32", "rife4.22-s0.5-fp16", "rife4.22-s2-fp16", "rife4.22-ens-s0.5-fp32", "rife4.22-ens-fp16"] {
            assert!(is_export("rife4.22", id), "{id}");
        }
        assert!(!is_export("rife4.22", "rife4.22-lite-fp16"));
        assert!(is_export("rife4.22-lite", "rife4.22-lite-fp16"));
        assert!(!is_export("rife4.22", "rife4.22"));
        assert!(!is_export("rife4.22", "rife4.22-fp8"));
        assert!(!is_export("compact", "compact-onnx/x"));
        assert!(is_export("compact", "compact-fp16"));
        // No export id belongs to two methods of the table.
        for id in ["rife4.22-fp16", "rife4.25-s2-fp16", "deh264_span-fp32", "span-fp16"] {
            let owners = Family::ALL.iter().flat_map(|f| f.methods().iter().map(move |m| (*f, *m))).filter(|(f, m)| f.owns(m, id)).count();
            assert_eq!(owners, 1, "{id}");
        }
    }

    /// The analysis, matte and detection rows own their files (FlowNetS by name).
    #[test]
    fn analysis_rows_own_their_files() {
        for id in [
            "maxxvit-fp16",
            "flownets",
            // Mattes and detection.
            "isnet-anime-fp32",
            "yolov9-s-fp32",
        ] {
            let owners: Vec<&str> =
                Family::ALL.iter().flat_map(|f| f.methods().iter().map(move |m| (*f, *m))).filter(|(f, m)| f.owns(m, id)).map(|x| x.1).collect();
            assert_eq!(owners.len(), 1, "{id}: {owners:?}");
        }
    }

    /// Every model of the three registries has a row, whatever the worker said; the state follows
    /// its files.
    #[test]
    fn rows_follow_the_check_reply() {
        // The retired restoration and upscaling models have no row.
        let n = INTERP_MODELS.len()
            + effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.len()
            + effectcraft_ml_protocol::OFFERED_RESTORE_MODELS.len()
            + ANALYSIS_MODELS.len()
            + SEGMENT_MODELS.len()
            + DETECT_MODELS.len()
            + effectcraft_ml_protocol::SEPARATE_MODELS.len();
        let none = rows(None, &OnDisk::default(), &[]);
        assert_eq!(none.len(), n);
        assert!(none.iter().all(|r| r.state == RowState::OnDisk(false)));
        let disk = OnDisk { upscale: vec!["compact".into()], ..OnDisk::default() };
        assert_eq!(row(&rows(None, &disk, &[]), "compact").state, RowState::OnDisk(true));

        let reply = CheckReply {
            models: vec![
                file("rife4.22-fp16", true, true),
                file("rife4.22-fp32", false, false),
                file("rife4.22-s2-fp16", false, false),
                file("compact-fp16", true, false),
                file("anisd_span-fp16", false, true),
                file("whisper-small", false, true),
            ],
            ..CheckReply::default()
        };
        let mut reply = reply;
        reply.models[0].loaded = true;
        let r = rows(Some(&reply), &OnDisk::default(), &["compact-fp16".into()]);
        assert!(!row(&r, "rife4.22").loaded, "a stale `loaded` flag of the check doesn't count");
        assert_eq!(r.len(), n, "files of other models (speech) add no rows");
        let rife = row(&r, "rife4.22");
        assert_eq!(rife.state, RowState::Partial { present: 1, total: 3 });
        assert_eq!(rife.missing, ["rife4.22-fp32", "rife4.22-s2-fp16"]);
        assert_eq!(rife.missing_size, 2_000_000);
        assert_eq!(rife.size, 3_000_000);
        assert!(!rife.downloadable, "a missing file without a source (no mirror) can't be downloaded");
        assert_eq!(rife.licence, "MIT");
        let compact = row(&r, "compact");
        assert_eq!(compact.state, RowState::Installed);
        assert!(compact.loaded, "the worker's loaded ids mark the row");
        let span = row(&r, "anisd_span");
        assert_eq!(span.state, RowState::Missing);
        assert!(span.downloadable);
        assert_eq!(row(&r, "rife4.25").state, RowState::NoExport);
        assert_eq!(row(&r, "dehalo").state, RowState::NoExport);
    }

    /// The retired restoration models and upscalers are hidden entries: no row
    /// on the Models tab and no entry in the AI Processing / Comp upscale menus; the picks have
    /// rows and are offered.
    #[test]
    fn retired_restore_ids_are_hidden() {
        use effectcraft_ml_protocol::{OFFERED_RESTORE_MODELS, OFFERED_UPSCALE_MODELS, RETIRED_RESTORE_MODELS, RETIRED_UPSCALE_MODELS};
        let r = rows(None, &OnDisk::default(), &[]);
        for m in RETIRED_RESTORE_MODELS.iter().chain(RETIRED_UPSCALE_MODELS) {
            assert!(!r.iter().any(|row| row.method == *m), "{m} has a row");
            assert!(!crate::panels::ai_process::offered(m), "{m} is offered");
        }
        for m in OFFERED_RESTORE_MODELS.iter().chain(OFFERED_UPSCALE_MODELS) {
            assert!(r.iter().any(|row| row.method == *m), "{m} has no row");
            assert!(crate::panels::ai_process::offered(m), "{m}");
        }
        assert_eq!(row(&r, "restormer_defocus").label, "Deblur, out of focus · Best (Restormer)");
        assert_eq!(row(&r, "bhi_realplksr").label, "Live action 4× · Best (RealPLKSR 4×)");
    }

    /// Download is off without a mirror (with the way out in its hover text), for a model with no
    /// export, before the first check and when the worker can't start.
    #[test]
    fn download_needs_a_source() {
        let reply = CheckReply { models: vec![file("rife4.22-fp16", false, false), file("anisd_span-fp16", false, true)], ..CheckReply::default() };
        let r = rows(Some(&reply), &OnDisk::default(), &[]);
        let (on, why) = download_state(row(&r, "rife4.22"), None, true, None);
        assert!(!on);
        assert!(why.starts_with("Not available for download") && why.contains("rife4.22-fp16.onnx"), "{why}");
        assert_eq!(download_state(row(&r, "anisd_span"), None, true, None), (true, String::new()));
        let (on, why) = download_state(row(&r, "rife4.25"), None, true, None);
        assert!(!on && why.starts_with("Not available for download"), "{why}");
        let (on, why) = download_state(
            row(&r, "anisd_span"),
            Some("AI runtime: CUDA DLLs missing (cublas64_13.dll): copy them into the runtime folder's cuda\\bin"),
            true,
            None,
        );
        assert!(!on && why.contains("cublas64_13.dll"), "{why}");
        let before = rows(None, &OnDisk::default(), &[]);
        assert!(!download_state(row(&before, "anisd_span"), None, false, None).0, "ask the worker first");
    }

    /// AI Engine ▸ Models lists Voice Isolation under Audio: Fast is installed with
    /// its four DeepFilterNet3 files there; with one missing it is partial and names the file and
    /// where it goes (the models folder of `runtime.json`); Best's export alone makes its row.
    #[test]
    fn the_audio_rows_follow_the_voice_isolation_files() {
        let audio = |id: &str, path: &str, present: bool| ModelStatus { manual: true, file: path.into(), ..file(id, present, false) };
        let fast = |config: bool| {
            vec![
                audio("dfn3-enc", "audio/dfn3/enc.onnx", true),
                audio("dfn3-erb-dec", "audio/dfn3/erb_dec.onnx", true),
                audio("dfn3-df-dec", "audio/dfn3/df_dec.onnx", true),
                audio("dfn3-config", "audio/dfn3/config.ini", config),
                audio("htdemucs-vocals", "audio/htdemucs/htdemucs_vocals.onnx", false),
                file("whisper-small", false, true),
            ]
        };
        let r = rows(Some(&CheckReply { models: fast(true), ..CheckReply::default() }), &OnDisk::default(), &[]);
        let f = row(&r, "dfn3");
        assert_eq!((f.family, f.state.clone(), f.files.len()), (Family::Audio, RowState::Installed, 4));
        assert_eq!(f.label, "Voice Isolation Fast (DeepFilterNet3)");
        let best = row(&r, "htdemucs");
        assert_eq!((best.state.clone(), best.files.len(), best.manual), (RowState::Missing, 1, true));
        let r = rows(Some(&CheckReply { models: fast(false), ..CheckReply::default() }), &OnDisk::default(), &[]);
        let f = row(&r, "dfn3");
        assert_eq!(f.state, RowState::Partial { present: 3, total: 4 });
        assert_eq!((f.missing.clone(), f.manual_files.clone()), (vec!["dfn3-config".to_string()], vec!["audio/dfn3/config.ini".to_string()]));
        crate::i18n::set_current("en");
        let rt = Runtime { models_dir: Some(std::path::PathBuf::from("M")), ..Runtime::default() };
        let (on, why) = download_state(f, None, true, Some(&rt));
        let want = std::path::PathBuf::from("M").join("audio").join("dfn3").join("config.ini");
        assert!(!on && why.contains(&want.display().to_string()) && !why.contains("frame-weights"), "{why}");
        // No models folder known: the hint names the folder, not a guessed path.
        let (_, why) = download_state(f, None, true, None);
        assert!(why.contains("<models folder>") && why.contains("config.ini"), "{why}");
    }
}
