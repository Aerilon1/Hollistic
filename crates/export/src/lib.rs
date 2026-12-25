//! Render Queue jobs: render a composition's time span and write it through an output module.
//!
//! | Format | Container / files | Video | Alpha | Audio |
//! |---|---|---|---|---|
//! | H.264 | MP4 | `craft_video::h264` High, 8-bit 4:2:0 BT.709 limited, VBR | no | AAC-LC (`craft_audio::aac`), mono/stereo |
//! | ProRes | QuickTime MOV | FilmCraft ProRes 422 Proxy/LT/422/HQ, 10-bit; 4444/4444 XQ 4:4:4 | 4444 (16-bit alpha coding) | PCM 16/24-bit or 32-bit float, mono/stereo |
//! | Uncompressed | QuickTime MOV (`raw `) | 8-bit RGB (depth 24, rows padded to even bytes) or ARGB (depth 32) | RGB + Alpha (straight or premultiplied) | PCM 16/24-bit or 32-bit float, mono/stereo |
//! | PNG / JPEG / TIFF sequence | one file per frame | 8-bit | PNG, TIFF | — |
//! | OpenEXR sequence | one file per frame, scan lines | 32-bit float (default) or half float, linear light, premultiplied; compression None, RLE, ZIPS, ZIP (default), PIZ, PXR24, B44, B44A, DWAA, DWAB | yes | — |
//! | Targa sequence | one file per frame | uncompressed 8-bit: 24-bit RGB, 32-bit RGB + Alpha (8 alpha bits), 8-bit grey for Alpha; top-left origin | yes (straight or premultiplied) | — |
//! | Animated GIF | GIF89a | 256-colour palette per frame (NeuQuant) | 1-bit | — |
//! | WebM | WebM (Matroska) | VP9 profile 0 (`craft_video::vp9`: key + inter frames, a key frame every 2 s, loop filter), 8-bit 4:2:0; or AV1 (`craft_video::av1`) | VP9 alpha (BlockAdditional) | Opus (`effectcraft-opusenc`: SILK / hybrid / CELT by bitrate and application), 48 kHz |
//! | HEVC | MP4 (`hvc1`) | `craft_video::hevc` Main / Main 10 4:2:0, I + P slices, bitrate or constant quality, level, key-frame interval | no | AAC-LC (`craft_audio::aac`) |
//! | AV1 | MP4 (`av01`) | `craft_video::av1` Main 8/10-bit 4:2:0, key + inter frames | no | AAC-LC (`craft_audio::aac`) |
//! | WAV / AIFF | RIFF WAVE / AIFF (AIFF-C for float) | — | — | PCM 16/24-bit or 32-bit float, mono/stereo (audio only) |
//!
//! Every frame goes through the internal `pipeline` module: the Render Settings overrides (Effects, Solo Switches,
//! Guide Layers, Frame Blending, Motion Blur, Color Depth), field rendering (two fields half a
//! frame apart woven line by line, with optional 3:2 pulldown from film frames at 4/5 of the
//! rate), then the Output Module's Crop (edges or the region of interest) and Resize. Channels
//! may be RGB, RGB + Alpha (straight or premultiplied) or the alpha matte alone. With Use Storage
//! Overflow and a [`StorageQuota`] hook, files that don't fit go to the overflow folders. A
//! render log (Errors Only / Plus Settings / Plus Per Frame Info) is written next to the output.
//!
//! Frames are rendered in parallel (streamed through a moving window, `stream`)
//! and handed to the encoder in order. They share the job's layer cache, as viewer frames share the viewer's:
//! static and transform-only layers render once per job. Progress is reported (per frame, at most every
//! 50 ms) through a callback that can cancel the job by returning `false`. Codecs and the MP4/MOV muxer are FilmCraft's pure-Rust crates
//!; nothing outside this crate touches them.
//!
//! H.264 requires even dimensions: odd output sizes are cropped by one pixel (padded when the
//! output is a single pixel wide/high).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

// The export's failed footage reads.
mod decode_ahead;
pub use decode_ahead::{DECODE_AHEAD_ENV, set_decode_ahead};
mod decode_watch;
// Markers as MP4 / MOV chapters.
mod chapters;
mod encode;
// One render for several Output Modules.
mod fanout;
#[doc(hidden)]
pub use fanout::{Feed, FeedCharges, set_feed_bytes};
pub use fanout::{can_share, export_many, share_blocker};
pub mod exr_out;
mod hevc_av1;
#[doc(hidden)]
pub mod inflight; // GPU frames in flight by frame size and card (public for the `it` tests)
// Output Module ▸ Loudness.
mod loudness;
// NVIDIA NVENC (Output Module ▸ Encoder).
mod nvenc;
pub use nvenc::{NVENC_MULTI_PASS_ENV, force_nvenc_failure_after, force_nvenc_resume, force_nvenc_unavailable, set_nvenc_multi_pass}; // the 2nd, 3rd, 4th: tests
mod out;
// Hollistic: a movie whose NVENC session breaks carries on from its last whole group of pictures.
mod pipeline;
mod resume;
pub use pipeline::apply_render_settings; // The queue's processed-audio prepare (`effectcraft_host`)
// 8 or 16-bit frames for the encoders.
mod pixels;
pub mod record; // Hollistic: movies written while they are recorded (File > Record)
// Exports read and write the disk cache's layer entries.
mod warm;
pub use warm::{export_salt, prerender};
// The streaming frame pipeline and the stage clocks.
mod stream;
mod timings;
mod uncompressed;
mod webm;
mod webm_av1;

use web_time::Instant;

use effectcraft_project::render_queue::{AudioOutput, Channels, OutputFormat, OutputModule, RenderLog, RenderQuality, RenderSettings, sequence_path};
use effectcraft_project::{Comp, ItemId, Project};
use effectcraft_raster::Image;
use effectcraft_render::{ExprHost, FootageSource};

pub use effectcraft_project::render_queue;
pub use effectcraft_project::render_queue::StorageQuota;
pub use encode::set_worker_conversion;
pub use out::Sink;
pub(crate) use pipeline::Cx;
pub use pipeline::{CACHE_BUDGET, GPU_INFLIGHT_MAX, RENDERER_ENV, auto_gpu_frames, pick_renderer};
pub use stream::set_stream_workers;
pub use timings::StageTimes;

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("composition not found")]
    NoComp,
    #[error("cancelled")]
    Cancelled,
    #[error("i/o: {0}")]
    Io(String),
    #[error("encode: {0}")]
    Encode(String),
    #[error("{0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, ExportError>;

fn io(e: impl std::fmt::Display) -> ExportError {
    ExportError::Io(e.to_string())
}

/// One export: a comp, its Render Settings and Output Module, and the resolved output path.
pub struct Job<'a> {
    pub project: &'a Project,
    pub footage: &'a dyn FootageSource,
    pub expr: Option<&'a dyn ExprHost>,
    /// GPU compositor: used for every frame of the job when the project's renderer is Mercury
    /// GPU Acceleration (frames it declines render on the CPU).
    pub accel: Option<&'a dyn effectcraft_render::Accelerator>,
    pub comp: ItemId,
    pub settings: &'a RenderSettings,
    pub output: &'a OutputModule,
    /// Output file. For image sequences a run of `#` (or `[#####]`) becomes the frame number; a
    /// path without one gets `_NNNNN` before the extension.
    pub path: &'a str,
    /// Hand finished files to this instead of writing them to disk (web downloads, tests).
    pub sink: Option<&'a Sink>,
    /// Settings ▸ General ▸ Switches Affect Nested Comps (see `RenderOpts::nested_switches`).
    pub nested_switches: bool,
    /// Render log, storage overflow.
    pub options: JobOptions<'a>,
}

/// Job options beyond the Render Settings and Output Module.
#[derive(Default)]
pub struct JobOptions<'a> {
    /// The render log written next to the output.
    pub log: RenderLog,
    /// What the log calls the job (e.g. "#2 Main Comp").
    pub label: String,
    /// Free-space hook for Use Storage Overflow (`None`: never full).
    pub storage: Option<&'a dyn StorageQuota>,
    /// Overflow folders, in order.
    pub overflow: Vec<String>,
    /// The session's persistent disk cache: the job's layer cache reads the layer
    /// entries an earlier export or idle pre-rendering wrote there and writes its slow ones
    /// (`Cx::new`). `None`: memory only, as before.
    pub disk: Option<std::sync::Arc<effectcraft_render::disk_cache::DiskCache>>,
    /// The in-flight frame budget the job's renders count against (`None`: the
    /// process's, [`effectcraft_render::frame_budget::global`]; tests give their own).
    pub frame_budget: Option<&'static effectcraft_render::frame_budget::FrameBudget>,
    /// Layer caches shared by the consecutive jobs of a Render Queue run: the job
    /// renders through them instead of fresh ones, and leaves the accelerator's pooled working
    /// textures for the next job (whoever holds the caches calls
    /// [`effectcraft_render::Accelerator::render_end`] after the last one). `None`: the job
    /// starts cold and trims the pool when it ends, as a one-off export does.
    pub caches: Option<JobCaches<'a>>,
    /// The compositor of the job's frames (`Backend::Gpu` or `Backend::Cpu`; `Auto` counts as unset), shared by the output modules of
    /// one queue item: when it holds a choice the job renders on it; otherwise the job stores
    /// the compositor it chose there, so the item's other output modules encode the same
    /// frames. `None`: the job decides alone.
    pub renderer: Option<&'a std::sync::Mutex<Option<effectcraft_render::Backend>>>,
    /// Settings ▸ Memory & CPU ▸ GPU Frames Rendered at Once: 1 to 3, or `None` for Auto (from
    /// the device memory a frame measured). `EFFECTCRAFT_GPU_INFLIGHT` overrides it.
    pub gpu_frames: Option<usize>,
    /// Reads the bytes of memory the system can hand out now (`None`: unknown), for Auto's CPU
    /// frames in flight: read at most once per job, when a job renders on the CPU after
    /// a GPU frame measured a frame's working memory. `None`: CPU frames are capped only by
    /// `EFFECTCRAFT_CPU_INFLIGHT`.
    pub free_memory: Option<&'a (dyn Fn() -> Option<u64> + Sync)>,
}

/// The layer caches of a Render Queue run (see [`JobOptions::caches`]): one per compositor,
/// because a buffer an effect made on the GPU is not the CPU's, and neither may stand in for
/// the other.
#[derive(Clone, Copy)]
pub struct JobCaches<'a> {
    pub gpu: &'a effectcraft_render::LayerCache,
    pub cpu: &'a effectcraft_render::LayerCache,
}

/// The compositor a job's frames render on: the GPU's (GPU Acceleration, with an
/// accelerator) or the CPU's frame-parallel one (Software Rendering). The whole job renders
/// on one of them, never a mix: the two differ slightly. A GPU project with an accelerator
/// measures both on its first frames and renders the job on the faster; the choice is
/// in the render log. `EFFECTCRAFT_RQ_RENDERER=gpu|cpu|auto` overrides the measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JobRenderer {
    Gpu,
    Cpu,
}

/// Progress after a batch of frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub elapsed: f64,
    /// What limits the export so far (`decode-bound`, `render-bound`,
    /// `encode-bound`, `audio-bound`), once it has run for 2 s.
    pub stage: Option<&'static str>,
}

impl Progress {
    pub fn fraction(&self) -> f64 {
        if self.total == 0 { 0.0 } else { self.done as f64 / self.total as f64 }
    }
    /// Estimated seconds remaining.
    pub fn remaining(&self) -> Option<f64> {
        (self.done > 0).then(|| self.elapsed / self.done as f64 * self.total.saturating_sub(self.done) as f64)
    }
}

/// What an export produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// The movie file, or the first file of a sequence.
    pub path: String,
    pub frames: u64,
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub bytes: u64,
    pub audio: bool,
    /// The render log, when one was written.
    pub log: Option<String>,
    /// Files that went to an overflow folder.
    pub overflow: Vec<String>,
    /// Where the time went.
    pub timings: Option<StageTimes>,
    /// The export's notes (footage that failed to decode, an NVENC fallback,
    /// which compositor rendered it), whether or not a render log was written.
    pub notes: Vec<Note>,
}

/// One of an export's [`Report::notes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    pub text: String,
    /// Footage failed to decode: the export finished, but not as the project shows it.
    pub warning: bool,
}

/// Overlap rendering the next batch with encoding the current one (on by default; the
/// output is identical either way). Process-wide; tests compare both modes.
#[doc(hidden)]
pub fn set_render_overlap(on: bool) {
    pipeline::OVERLAP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Formats this build can write (all of them; kept as the hook for optional encoders).
pub fn available_formats() -> Vec<OutputFormat> {
    OutputFormat::ALL.to_vec()
}

/// The size of the written frames for a job (crop, resize; H.264 rounds to even).
pub fn output_size(comp: &Comp, settings: &RenderSettings, output: &OutputModule) -> (u32, u32) {
    output.output_size(comp, settings)
}

/// Whether the format and audio settings request an audio track. MP4 omits
/// the track if the selected time span contains no complete audio sample.
pub fn wants_audio(job: &Job) -> bool {
    if job.output.format.is_audio_only() {
        return true; // WAV / AIFF are the audio: Audio Output doesn't apply to them
    }
    job.output.format.supports_audio()
        && match job.output.audio {
            AudioOutput::On => true,
            AudioOutput::Off => false,
            AudioOutput::Auto if solo_all_off_changes_audio(job) => {
                // All Off can bring back clips the saved project holds silent.
                let mut p = job.project.clone();
                pipeline::apply_overrides(&mut p, job);
                effectcraft_render::audio::comp_has_audio(&p, job.comp)
            }
            AudioOutput::Auto => effectcraft_render::audio::comp_has_audio(job.project, job.comp),
        }
}

/// The bits per second of the sound track `job` writes beside its video, at its
/// encoder's own rate (AAC in MP4, PCM in MOV, Opus in WebM); 0 when it writes none ([`wants_audio`]),
/// and for WAV / AIFF, whose file is the audio. Segment Movie Files adds it to the video's rate.
pub fn audio_track_bitrate(job: &Job) -> f64 {
    if job.output.format.is_audio_only() || !wants_audio(job) {
        return 0.0;
    }
    match job.output.format {
        OutputFormat::WebM => f64::from(webm::opus_bitrate(job.output)),
        OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 | OutputFormat::ProRes | OutputFormat::Uncompressed => encode::audio_bitrate(job.output),
        _ => 0.0,
    }
}

/// Solo Switches is All Off and a sequence has a soloed audio track.
fn solo_all_off_changes_audio(job: &Job) -> bool {
    job.settings.solo == effectcraft_project::render_queue::CurrentOrOff::AllOff
        && job.project.comps().any(|(_, c)| c.edit.as_ref().is_some_and(|e| e.audio_tracks.iter().any(|t| t.solo)))
}

/// Run the export (blocking). `progress` is called after every batch; returning `false` cancels.
pub fn export(job: &Job, progress: &mut dyn FnMut(&Progress) -> bool) -> Result<Report> {
    effectcraft_render::passes::block_on(export_async(job, progress))
}

/// [`export`] as a future: with an accelerator whose readbacks are deferred (WebGPU in a
/// browser worker) every frame renders in passes, awaiting the device in between
/// ([`effectcraft_render::passes`]); otherwise it never waits and frames render in parallel
/// batches as in [`export`].
pub async fn export_async(job: &Job<'_>, progress: &mut dyn FnMut(&Progress) -> bool) -> Result<Report> {
    let t0 = Instant::now();
    let cx = Cx::new(job);
    // Hollistic: a frame too big for this machine fails the job with the reason before anything
    // is written, instead of aborting the app on its first frame.
    if let Some(comp) = job.project.comp(job.comp) {
        let (bytes, cap) = (cx.frame_bytes(comp), effectcraft_render::frame_budget::single_frame_cap());
        if bytes > cap {
            return Err(ExportError::Unsupported(format!(
                "each frame of this render needs about {:.1} GB, more than this computer can spare ({:.1} GB): lower the resolution or the output size",
                bytes as f64 / (1u64 << 30) as f64,
                cap as f64 / (1u64 << 30) as f64
            )));
        }
    }
    // A job of a Render Queue run leaves the pooled working textures warm for the next one.
    let render = RenderEnd(job.accel.filter(|_| job.options.caches.is_none()));
    if let Some(a) = job.accel {
        a.render_begin();
    }
    let mut r = export_with(&cx, progress, t0).await;
    drop(render);
    if matches!(r, Err(ExportError::Cancelled)) {
        cx.remove_cancelled_outputs()?;
        return r;
    }
    // A shared render's module that NVENC failed under Automatic exports again on its
    // own (`fanout::module`): its partial movie goes first (with Storage Overflow on it pushed the
    // new one to an overflow folder and stayed behind as a corrupt output).
    if job.output.encoder == effectcraft_project::render_queue::VideoEncoder::Auto
        && matches!(cx.fan, fanout::Role::Module(..))
        && r.as_ref().err().and_then(nvenc::mid_export_failure).is_some()
    {
        cx.discard_written_since(0);
    }
    // Decode failures and the compositor become notes (the log prints them too).
    let warnings = cx.finish_notes(r.is_ok());
    // The stage clocks: the report, the render log and the app log.
    if let Ok(rep) = &mut r {
        let mut times = cx.clock.finish(t0.elapsed().as_secs_f64(), job.footage.decode_counters());
        times.decode_wait = cx.watch.wait_seconds();
        log::info!(target: "effectcraft_export", "Timings: {}", times.line());
        rep.timings = Some(times);
    }
    let log = cx.write_log(&r, t0.elapsed().as_secs_f64());
    cx.keep_outputs(); // Finished or failed: the earlier files moved aside go
    if let Ok(rep) = &mut r {
        rep.log = log;
        rep.overflow = cx.overflowed.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let notes = cx.notes.lock().unwrap_or_else(|e| e.into_inner()).clone();
        rep.notes = notes.into_iter().map(|text| Note { warning: warnings.contains(&text), text }).collect();
    }
    r
}

/// Calls [`effectcraft_render::Accelerator::render_end`] when dropped: after the export, and
/// also when it panics or its future is dropped (a browser worker aborting it).
struct RenderEnd<'a>(Option<&'a dyn effectcraft_render::Accelerator>);

impl Drop for RenderEnd<'_> {
    fn drop(&mut self) {
        if let Some(a) = self.0 {
            a.render_end();
        }
    }
}

async fn export_with(cx: &Cx<'_>, progress: &mut dyn FnMut(&Progress) -> bool, t0: Instant) -> Result<Report> {
    let comp = cx.comp().ok_or(ExportError::NoComp)?;
    let total = cx.settings.frame_count(comp);
    // The clock and the footage source for the running bottleneck word.
    let mut st = State { t0, total, done: 0, progress, clock: Some(&cx.clock), footage: Some(cx.footage), last_call: f64::NEG_INFINITY };
    st.advance(0)?;
    crate::loudness::prepare(cx, &mut st)?;
    let (w, h) = output_size(comp, cx.settings, cx.output);
    let mut report = match cx.output.format {
        OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 | OutputFormat::ProRes | OutputFormat::Uncompressed => {
            encode::movie(cx, comp, w, h, &mut st).await?
        }
        OutputFormat::Gif => gif_export(cx, comp, w, h, &mut st).await?,
        OutputFormat::WebM => webm::webm(cx, comp, w, h, &mut st).await?,
        OutputFormat::Wav => webm::audio_file(cx, comp, false, &mut st)?,
        OutputFormat::Aiff => webm::audio_file(cx, comp, true, &mut st)?,
        f if f.is_sequence() => sequence(cx, comp, w, h, &mut st).await?,
        f => return Err(ExportError::Unsupported(f.label().into())),
    };
    report.seconds = t0.elapsed().as_secs_f64();
    report.frames = total;
    (report.width, report.height) = (w, h);
    Ok(report)
}

pub(crate) struct State<'p> {
    t0: Instant,
    total: u64,
    done: u64,
    progress: &'p mut dyn FnMut(&Progress) -> bool,
    /// The job's stage clocks and footage source (the running bottleneck word).
    clock: Option<&'p timings::Clock>,
    footage: Option<&'p dyn FootageSource>,
    /// Seconds into the export of the last callback.
    last_call: f64,
}

/// Frames are counted one by one: the progress callback (and with it the cancel
/// check) runs at most this often, and always for the first and the last frame.
const PROGRESS_INTERVAL: f64 = 0.05;

/// The running bottleneck word shows from this many seconds into an export.
const STAGE_AFTER: f64 = 2.0;

impl State<'_> {
    fn snapshot(&self) -> Progress {
        let elapsed = self.t0.elapsed().as_secs_f64();
        // The running bottleneck word.
        let stage = self.clock.filter(|_| elapsed >= STAGE_AFTER).map(|c| c.finish(elapsed, self.footage.and_then(|f| f.decode_counters())).bottleneck());
        Progress { done: self.done, total: self.total, elapsed, stage }
    }
    /// Count `n` more frames; `Err(Cancelled)` when the callback says stop.
    pub(crate) fn advance(&mut self, n: u64) -> Result<()> {
        self.done += n;
        // rate-limited (see `PROGRESS_INTERVAL`).
        let now = self.t0.elapsed().as_secs_f64();
        if n > 0 && self.done < self.total && now - self.last_call < PROGRESS_INTERVAL {
            return Ok(());
        }
        self.last_call = now;
        let p = self.snapshot();
        if (self.progress)(&p) { Ok(()) } else { Err(ExportError::Cancelled) }
    }
}

/// Frames per parallel batch.
pub(crate) fn batch_size() -> u64 {
    rayon::current_num_threads().clamp(2, 16) as u64
}

/// Crop/pad 8-bit RGBA to `w`×`h` (codec rounding).
// Generic over the sample type (8 or 16-bit), the same crop / pad.
pub(crate) fn fit<T: Copy + Default>(px: Vec<T>, iw: u32, ih: u32, w: u32, h: u32) -> Vec<T> {
    if iw == w && ih == h {
        return px;
    }
    let mut out = vec![T::default(); (w * h * 4) as usize];
    for y in 0..h.min(ih) as usize {
        let n = w.min(iw) as usize * 4;
        out[y * w as usize * 4..y * w as usize * 4 + n].copy_from_slice(&px[y * iw as usize * 4..y * iw as usize * 4 + n]);
    }
    out
}

/// The number of output frame 0's file: the comp frame number (sequence numbering follows comp
/// frames, like AE), or the output module's starting number.
fn first_frame_number(job: &Job, comp: &Comp) -> i64 {
    job.output.first_number(job.settings, comp)
}

async fn sequence(cx: &Cx<'_>, comp: &Comp, w: u32, h: u32, st: &mut State<'_>) -> Result<Report> {
    let f0 = first_frame_number(cx, comp);
    let fmt = cx.output.format;
    let channels = match cx.output.channels {
        Channels::Rgba if !fmt.supports_alpha() => Channels::Rgb,
        c => c,
    };
    let mut bytes = 0u64;
    // The frames stream in order (Cx::stream), each file written on the frame
    // workers; a frame whose file exists (Skip Existing Files) counts as done when the next
    // rendered one does.
    let ks: Vec<u64> = (0..st.total).filter(|k| !(cx.settings.skip_existing && cx.frame_exists(&sequence_path(cx.path, f0 + *k as i64)))).collect();
    let mut counted = 0u64;
    cx.clock.set_encode_on_workers(); // The bottleneck word reads it per thread
    cx.stream(
        comp,
        &ks,
        |k, img| -> Result<u64> {
            let _t = cx.time(timings::Stage::Encode);
            let path = sequence_path(cx.path, f0 + k as i64);
            // Encode in memory first: the storage hook decides where it fits.
            let mut buf = std::io::Cursor::new(Vec::new());
            write_still(cx, &mut buf, img, comp, StillOutput { format: fmt, channels, size: (w, h), quality: cx.output.quality })?;
            let data = buf.into_inner();
            let path = cx.place(&path, data.len() as u64);
            let mut f = cx.create(&path)?;
            std::io::Write::write_all(&mut f, &data).map_err(io)?;
            f.finish()
        },
        |k, r| {
            bytes += r?;
            st.advance((k + 1).saturating_sub(counted))?;
            counted = k + 1;
            Ok(())
        },
    )
    .await?;
    if counted < st.total {
        st.advance(st.total - counted)?;
    }
    Ok(Report {
        path: sequence_path(cx.path, f0),
        frames: 0,
        width: w,
        height: h,
        seconds: 0.0,
        bytes,
        audio: false,
        log: None,
        overflow: vec![],
        timings: None,
        notes: vec![],
    })
}

struct StillOutput {
    format: OutputFormat,
    channels: Channels,
    size: (u32, u32),
    quality: u8,
}

fn write_still<W: std::io::Write + std::io::Seek>(cx: &Cx, file: &mut W, img: &Image, comp: &Comp, output: StillOutput) -> Result<()> {
    let StillOutput { format: fmt, channels, size: (w, h), quality } = output;
    use image::{ExtendedColorType, ImageEncoder};
    match fmt {
        OutputFormat::ExrSequence => {
            // Linear light, premultiplied (the EXR convention); RGB keeps alpha = 1 over the background.
            // Colour is floored at 0 but not capped at 1: a 32 bpc frame's over-range values survive.
            // The frame was rendered without the HDR step (`RenderOpts::skip_hdr_step`) and is
            // decoded with the output space's curve, in the output space's primaries.
            let pipe = effectcraft_render::color::Pipe::of(&cx.project.settings);
            let dec = pipe.output_linear();
            let lin3 = |c: [f32; 3]| dec.apply(c.map(|v| v.max(0.0)));
            let mut data = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    let p = if x < img.width && y < img.height { img.data[img.idx(x, y)] } else { [0.0; 4] };
                    let (c, a) = match channels {
                        // Alpha is coverage, not encoded colour: written as it is.
                        Channels::Alpha => ([p[3].clamp(0.0, 1.0); 3], 1.0),
                        Channels::Rgba => {
                            let a = p[3].clamp(0.0, 1.0);
                            let c = if a > 0.0 { lin3([p[0] / a, p[1] / a, p[2] / a]).map(|v| v * a) } else { [0.0; 3] };
                            (c, a)
                        }
                        Channels::Rgb => {
                            // The background is added to the output-encoded frame as it is, as every other output
                            // does (`Image::to_rgba8_over`), then decoded with the frame: same colour as a PNG.
                            let k = 1.0 - p[3].clamp(0.0, 1.0);
                            (lin3([0, 1, 2].map(|i| p[i] + comp.background[i] * k)), 1.0)
                        }
                    };
                    data.extend_from_slice(&[c[0], c[1], c[2], a]);
                }
            }
            // Scan lines with the module's compression and sample type (`exr_out`), naming the primaries and
            // white the values are in (the output space's), for Nuke, AE and Blender.
            let om = cx.output;
            let chroma = Some(pipe.output_linear_space().exr_chromaticities());
            exr_out::write_rgba(file, &data, (w as usize, h as usize), (om.exr_compression, om.exr_bit_depth), chroma)
                .map_err(|e| ExportError::Encode(e.to_string()))
        }
        OutputFormat::JpegSequence => {
            let px = cx.pixels(img, comp, if channels == Channels::Alpha { Channels::Alpha } else { Channels::Rgb }, w, h);
            let rgb: Vec<u8> = px.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            image::codecs::jpeg::JpegEncoder::new_with_quality(file, quality.clamp(1, 100))
                .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
                .map_err(|e| ExportError::Encode(e.to_string()))
        }
        OutputFormat::PngSequence | OutputFormat::TiffSequence | OutputFormat::TargaSequence => {
            let px = cx.pixels(img, comp, channels, w, h);
            let (data, ct) = match channels {
                Channels::Rgba => (px, ExtendedColorType::Rgba8),
                Channels::Alpha => (px.as_chunks::<4>().0.iter().map(|p| p[0]).collect(), ExtendedColorType::L8),
                Channels::Rgb => (px.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(), ExtendedColorType::Rgb8),
            };
            match fmt {
                OutputFormat::PngSequence => image::codecs::png::PngEncoder::new(file).write_image(&data, w, h, ct),
                // Uncompressed (the encoder's run-length compression is off), top-left origin, the
                // alpha bits in the image descriptor: 8 for RGB + Alpha, 0 otherwise.
                OutputFormat::TargaSequence => image::codecs::tga::TgaEncoder::new(file).disable_rle().write_image(&data, w, h, ct),
                // (the TIFF encoder needs Seek)
                _ => image::codecs::tiff::TiffEncoder::new(file).write_image(&data, w, h, ct),
            }
            .map_err(|e| ExportError::Encode(e.to_string()))
        }
        f => Err(ExportError::Unsupported(format!("{} is not a still format", f.label()))),
    }
}

async fn gif_export(job: &Cx<'_>, comp: &Comp, w: u32, h: u32, st: &mut State<'_>) -> Result<Report> {
    if w > u16::MAX as u32 || h > u16::MAX as u32 {
        return Err(ExportError::Unsupported("GIF frames are limited to 65535 px".into()));
    }
    let path = job.place(job.path, 1);
    let mut file = job.create(&path)?;
    let mut enc = gif::Encoder::new(&mut file, w as u16, h as u16, &[]).map_err(|e| ExportError::Encode(e.to_string()))?;
    enc.set_repeat(if job.output.gif_loop { gif::Repeat::Infinite } else { gif::Repeat::Finite(0) }).map_err(|e| ExportError::Encode(e.to_string()))?;
    let rate = job.settings.rate(comp);
    // GIF delays are in 1/100 s: carry the rounding error so long animations keep their timing.
    let cs_per_frame = 100.0 * rate.den as f64 / rate.num as f64;
    let mut clock = 0.0f64;
    let mut emitted = 0u64;
    // The frames stream in order (Cx::stream); each is written as it arrives.
    let ks: Vec<u64> = (0..st.total).collect();
    job.stream(
        comp,
        &ks,
        |_, img| {
            // A GIF palette gains nothing from dither noise.
            let mut px = job.pixels_with(img, comp, job.output.channels, w, h, false);
            gif::Frame::from_rgba_speed(w as u16, h as u16, &mut px, 10)
        },
        |_, mut f: gif::Frame<'static>| {
            clock += cs_per_frame;
            let d = (clock.round() as u64).saturating_sub(emitted).max(1);
            emitted += d;
            f.delay = d.min(u16::MAX as u64) as u16;
            if job.output.channels == Channels::Rgba {
                f.dispose = gif::DisposalMethod::Background;
            }
            {
                let _t = job.time(timings::Stage::Encode);
                enc.write_frame(&f).map_err(|e| ExportError::Encode(e.to_string()))?;
            }
            st.advance(1)
        },
    )
    .await?;
    drop(enc);
    let bytes = file.finish()?;
    Ok(Report { path, frames: 0, width: w, height: h, seconds: 0.0, bytes, audio: false, log: None, overflow: vec![], timings: None, notes: vec![] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_crops_and_pads() {
        let px: Vec<u8> = (0..3 * 3 * 4).map(|v| v as u8).collect();
        let c = fit(px.clone(), 3, 3, 2, 2);
        assert_eq!(c.len(), 16);
        assert_eq!(&c[0..8], &px[0..8]);
        assert_eq!(&c[8..16], &px[12..20]);
        let p = fit(px, 3, 3, 4, 4);
        assert_eq!(p.len(), 64);
        assert_eq!(&p[12..16], &[0, 0, 0, 0]);
        assert_eq!(OutputFormat::H264.coded_size(1, 101), (2, 100));
        assert_eq!(OutputFormat::Gif.coded_size(1, 101), (1, 101));
    }
}
