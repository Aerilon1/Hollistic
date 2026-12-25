//! A fully wired [`Session`]: footage decoding through `effectcraft-media` (FilmCraft's codecs),
//! the media importer, the expression engine, JavaScript scripting (`effectcraft-script`) and
//! Render Queue export through `effectcraft-export` (craft-libs' encoders). Frontends (desktop,
//! CLI, MCP, web) start here.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::sync::Arc;

use effectcraft_engine::project::render_queue::OutputFormat;
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Importer, Session};
use effectcraft_project::Footage;
pub use effectcraft_script as script;

pub mod app_dirs;
#[cfg(not(target_arch = "wasm32"))]
pub mod recorder; // Hollistic: File > Record > Screen / Webcam

struct MediaImporter;

impl Importer for MediaImporter {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        effectcraft_media::probe(path).map_err(|e| e.import_message())
    }
    fn probe_noting(&self, path: &str) -> Result<(Footage, Option<String>), String> {
        effectcraft_media::probe_noting(path).map_err(|e| e.import_message())
    }
}

/// Render Queue export via `effectcraft-export`: to the file system, or to `sink` (the web app
/// turns written files into downloads).
#[derive(Default)]
pub struct FileExporter {
    pub sink: Option<Arc<effectcraft_export::Sink>>,
}

impl Exporter for FileExporter {
    fn formats(&self) -> Vec<OutputFormat> {
        effectcraft_export::available_formats()
    }
    fn supports_skip_existing(&self, settings: &effectcraft_project::render_queue::RenderSettings) -> bool {
        // The exporter's existence check precedes storage-overflow redirection.
        self.sink.is_none() && !cfg!(target_arch = "wasm32") && !settings.storage_overflow
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        effectcraft_engine::render::passes::block_on(self.export_async(job, progress))
    }

    fn export_async<'a>(
        &'a self,
        job: &'a ExportJob<'a>,
        progress: &'a mut dyn FnMut(u64, u64) -> bool,
    ) -> effectcraft_engine::render_queue::LocalFuture<'a, Result<ExportResult, String>> {
        // One export path, with the stage word dropped.
        Box::pin(async move { self.export_staged(job, &mut |done, total, _| progress(done, total)).await })
    }

    // The progress carries the running bottleneck word, the result the timings.
    fn export_staged<'a>(
        &'a self,
        job: &'a ExportJob<'a>,
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> effectcraft_engine::render_queue::LocalFuture<'a, Result<ExportResult, String>> {
        Box::pin(async move {
            let j = self.job(job); // shared with `export_many_staged`
            result(effectcraft_export::export_async(&j, &mut |p| progress(p.done, p.total, p.stage)).await)
        })
    }

    // Idle pre-rendering for export (`effectcraft_export::prerender`).
    fn prerender(&self, job: &ExportJob, frames: &[u64], go: &mut dyn FnMut() -> bool) -> usize {
        effectcraft_export::prerender(&self.job(job), frames, go)
    }

    // The sound track's rate, by the export's own rule and encoder settings.
    fn audio_bitrate(&self, job: &ExportJob) -> f64 {
        effectcraft_export::audio_track_bitrate(&self.job(job))
    }

    // The export's Render Settings overrides, for the processed-audio prepare.
    fn apply_render_settings(&self, project: &mut effectcraft_project::Project, settings: &effectcraft_project::render_queue::RenderSettings) {
        effectcraft_export::apply_render_settings(project, settings);
    }

    // Several Output Modules of one item rendered once (`effectcraft_export::export_many`).
    fn export_many_staged<'a>(
        &'a self,
        jobs: &'a [ExportJob<'a>],
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> Option<effectcraft_engine::render_queue::LocalFuture<'a, Vec<Result<ExportResult, String>>>> {
        let js: Vec<effectcraft_export::Job<'a>> = jobs.iter().map(|j| self.job(j)).collect();
        if !effectcraft_export::can_share(&js) {
            return None;
        }
        Some(Box::pin(async move { effectcraft_export::export_many(&js, &mut |p| progress(p.done, p.total, p.stage)).into_iter().map(result).collect() }))
    }
}

impl FileExporter {
    /// The export layer's job for `job` (moved out of `export_staged`).
    fn job<'a>(&'a self, job: &'a ExportJob<'a>) -> effectcraft_export::Job<'a> {
        effectcraft_export::Job {
            project: job.project,
            footage: job.footage,
            expr: job.expr,
            accel: job.accel,
            comp: job.item.comp,
            settings: &job.item.settings,
            output: &job.item.output,
            path: job.path,
            sink: self.sink.as_deref(),
            options: effectcraft_export::JobOptions {
                log: job.item.log,
                label: job.label.clone(),
                storage: job.storage,
                overflow: job.project.render_prefs.overflow_folders.clone(),
                disk: job.disk.clone(),
                frame_budget: None, // The process's in-flight frame budget
                caches: job.caches.map(|c| effectcraft_export::JobCaches { gpu: &c.gpu, cpu: &c.cpu }),
                renderer: job.renderer,
                gpu_frames: job.gpu_frames,
                free_memory: Some(&free_memory),
            },
            nested_switches: job.nested_switches,
        }
    }
}

/// An export's result as the engine takes it (moved out of `export_staged`).
fn result(r: effectcraft_export::Result<effectcraft_export::Report>) -> Result<ExportResult, String> {
    match r {
        Ok(r) => Ok(ExportResult {
            path: r.path,
            frames: r.frames,
            width: r.width,
            height: r.height,
            bytes: r.bytes,
            seconds: r.seconds,
            audio: r.audio,
            log: r.log,
            overflow: r.overflow,
            timings: r.timings.as_ref().map(timings_json),
            warning: r.notes.iter().any(|n| n.warning),
            notes: r.notes.into_iter().map(|n| n.text).collect(),
        }),
        Err(effectcraft_export::ExportError::Cancelled) => Err(effectcraft_engine::render_queue::CANCELLED.into()),
        Err(e) => Err(e.to_string()),
    }
}

/// An export's stage times as JSON (seconds per stage in pipeline order, the
/// threads, the wall time, the decode counters and the bottleneck word).
pub fn timings_json(t: &effectcraft_export::StageTimes) -> serde_json::Value {
    let mut v = serde_json::Map::new();
    for (name, secs) in t.rows() {
        v.insert(name.into(), serde_json::json!(secs));
    }
    v.insert("wall".into(), serde_json::json!(t.wall));
    v.insert("threads".into(), serde_json::json!(t.threads));
    if let Some(d) = t.decode {
        v.insert("decode".into(), serde_json::json!({"seconds": d.seconds, "frames": d.decoded, "opened": d.opened, "hardware": d.hardware, "ahead": d.ahead, "aheadHits": d.ahead_hits}));
    }
    v.insert("decodeWait".into(), serde_json::json!(t.decode_wait));
    v.insert("bottleneck".into(), serde_json::json!(t.bottleneck()));
    serde_json::Value::Object(v)
}

/// The memory the system can hand out now, for an export's Auto CPU frames in flight.
fn free_memory() -> Option<u64> {
    effectcraft_engine::sysinfo::memory().map(|m| m.available)
}

/// A new session with media, import, expressions, scripting and export enabled.
pub fn session() -> Session {
    session_with_decoders().0
}

/// Why this GPU's NVENC can't encode `format` (its codec list asked in the
/// background; `None` until known, or when it can): the desktop app hands it to the Render Queue.
pub fn nvenc_missing(format: effectcraft_engine::project::render_queue::OutputFormat) -> Option<String> {
    effectcraft_media::nv_caps::nvenc_missing(format, effectcraft_media::nv_caps::nvenc_formats_now().as_deref())
}

/// [`session`] and a probe for the decoder sessions its media pool holds open now
/// (movie sources, GPU sessions: NVDEC and Media Foundation): the desktop app hands it to View ▸
/// Show Playback Stats.
pub fn session_with_decoders() -> (Session, Box<dyn Fn() -> (usize, usize)>) {
    // NVIDIA NVDEC on by default (Settings ▸ Import ▸ Hardware Accelerated Decoding);
    // the desktop app then applies the saved setting (`load_settings`).
    effectcraft_media::set_hardware_decode(effectcraft_engine::prefs::Prefs::default().import.hardware_decode);
    let pool = Arc::new(effectcraft_media::MediaPool::new());
    let probe = {
        let pool = pool.clone();
        Box::new(move || (pool.stats().open_movies, effectcraft_media::hardware_sessions()))
    };
    let mut session = Session {
        // The desktop app, the CLI and the MCP server share installed Roto Brush models.
        // The `roto` folder of the default models folder (the package's own in portable mode);
        // models installed earlier in `<config>/models` are still found there.
        models_dir: config_dir().map(|d| {
            let exe = std::env::current_exe().ok().and_then(|e| e.parent().map(std::path::Path::to_path_buf));
            effectcraft_components::folders::roto_dir(&effectcraft_components::folders::default_models_dir(
                &d,
                effectcraft_components::folders::portable_exe_dir(&d, exe.as_deref()),
            ))
        }),
        exporter: Some(Arc::new(FileExporter::default())),
        footage: pool,
        importer: Some(Arc::new(MediaImporter)),
        browser: Some(Arc::new(effectcraft_engine::drives_browser::DrivesBrowser::default())),
        expr: Some(Arc::new(effectcraft_expr::Expressions)),
        expr_check: Some(effectcraft_expr::check_syntax),
        ..Default::default()
    };
    effectcraft_script::install(&mut session);
    (session, probe)
}

/// The platform config directory for Hollistic (`EFFECTCRAFT_CONFIG_DIR` overrides):
/// `~/Library/Application Support/Hollistic` (macOS), `%APPDATA%\Hollistic` (Windows),
/// `$XDG_CONFIG_HOME/Hollistic` or `~/.config/Hollistic` (Linux and others; an older build's
/// `effectcraft` folder there is used while `Hollistic` doesn't exist). A `portable.txt`
/// beside the executable puts it in `HollisticData` there instead ([`app_dirs`]).
pub fn config_dir() -> Option<std::path::PathBuf> {
    app_dirs::current().dir.clone()
}

#[cfg(test)]
mod tests;
