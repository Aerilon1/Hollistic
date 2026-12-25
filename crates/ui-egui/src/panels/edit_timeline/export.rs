//! Hollistic: the Export window (File ▸ Export..., Ctrl+M and the timeline's Export button), in the
//! style of CapCut's and Filmora's: a name and folder, the kind of file, its size, frame rate and
//! quality, the range and the GPU encoder, with an estimate of the file size and the export's
//! progress in the window itself. A collapsed Advanced section holds the rarer choices.
//!
//! The Render Queue still does the work: Export queues the sequence (`renderQueue.add`), sets the
//! file's settings on the item (`renderQueue.setOutputModule`) and its path
//! (`renderQueue.setOutput`), and renders in the background (`renderQueue.render`). The size is an
//! Output Module resize after the frames are drawn, so frames that Cache Frames When Idle
//! pre-rendered for export (Settings ▸ Previews ▸ Pre-render Full resolution for export) are still
//! used at every size; a different frame rate draws frames at other times, and those are drawn anew.
//! The After Effects-style template dialogs, crop, field rendering and other options of the queue
//! stay in the data model (old projects load) but not in this window.

use super::*;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::project::render_queue::{
    AudioOutput, ChapterMode, OutputFormat, OutputModule, OutputUpscale, RenderQueueItem, RenderSettings, RenderStatus, TimeSpan,
};
use effectcraft_engine::project::render_templates::{TemplateKind, TemplateSlot};

/// The toolbar's Export button: "Exporting 42 %" from the current item's frames
/// (`done`, `total`), "Exporting" before the first frame is known.
pub(super) fn export_label(progress: Option<(u64, u64)>) -> String {
    match progress.filter(|(_, total)| *total > 0) {
        Some((done, total)) => crate::i18n::tr_args("Exporting {} %", &[&(done.saturating_mul(100) / total).min(100)]),
        None => crate::i18n::tr("Exporting").to_string(),
    }
}

/// The kinds of file the window offers. Other formats the queue can write (AV1, uncompressed
/// QuickTime, image sequences, AIFF) stay available to the CLI and old projects; still frames are
/// Composition ▸ Save Frame As.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    H264,
    Hevc,
    WebM,
    Gif,
    Audio,
    ProRes,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 6] =
        [ExportFormat::H264, ExportFormat::Hevc, ExportFormat::WebM, ExportFormat::Gif, ExportFormat::Audio, ExportFormat::ProRes];

    pub fn label(self) -> &'static str {
        match self {
            ExportFormat::H264 => "MP4 (H.264), recommended",
            ExportFormat::Hevc => "MP4 (HEVC), smaller file",
            ExportFormat::WebM => "WebM, for websites",
            ExportFormat::Gif => "Animated GIF",
            ExportFormat::Audio => "Audio only (WAV)",
            ExportFormat::ProRes => "ProRes, for editing in another app",
        }
    }
    /// `renderQueue.setOutputModule`'s `format`; also the automation id's last part.
    pub fn key(self) -> &'static str {
        match self {
            ExportFormat::H264 => "h264",
            ExportFormat::Hevc => "hevc",
            ExportFormat::WebM => "webm",
            ExportFormat::Gif => "gif",
            ExportFormat::Audio => "wav",
            ExportFormat::ProRes => "prores",
        }
    }
    pub fn output(self) -> OutputFormat {
        match self {
            ExportFormat::H264 => OutputFormat::H264,
            ExportFormat::Hevc => OutputFormat::Hevc,
            ExportFormat::WebM => OutputFormat::WebM,
            ExportFormat::Gif => OutputFormat::Gif,
            ExportFormat::Audio => OutputFormat::Wav,
            ExportFormat::ProRes => OutputFormat::ProRes,
        }
    }
    /// The window's choice for a queue format (others start on MP4).
    fn of(f: OutputFormat) -> ExportFormat {
        ExportFormat::ALL.into_iter().find(|e| e.output() == f).unwrap_or(ExportFormat::H264)
    }
    fn has_video(self) -> bool {
        self != ExportFormat::Audio
    }
    fn has_audio(self) -> bool {
        self != ExportFormat::Gif
    }
    fn has_quality(self) -> bool {
        matches!(self, ExportFormat::H264 | ExportFormat::Hevc | ExportFormat::WebM | ExportFormat::ProRes)
    }
    /// A target bitrate can be set (Advanced).
    fn has_bitrate(self) -> bool {
        matches!(self, ExportFormat::H264 | ExportFormat::Hevc | ExportFormat::WebM)
    }
    /// MP4 and MOV hold chapters.
    fn has_chapters(self) -> bool {
        matches!(self, ExportFormat::H264 | ExportFormat::Hevc | ExportFormat::ProRes)
    }
}

/// Resolution: the short side of the picture (a vertical video's width), or the sequence's own size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    Original,
    P2160,
    P1080,
    P720,
    P480,
}

impl Resolution {
    pub const ALL: [Resolution; 5] = [Resolution::Original, Resolution::P2160, Resolution::P1080, Resolution::P720, Resolution::P480];
    pub fn label(self) -> &'static str {
        match self {
            Resolution::Original => "Original",
            Resolution::P2160 => "4K",
            Resolution::P1080 => "1080p",
            Resolution::P720 => "720p",
            Resolution::P480 => "480p",
        }
    }
    fn short_side(self) -> Option<u32> {
        match self {
            Resolution::Original => None,
            Resolution::P2160 => Some(2160),
            Resolution::P1080 => Some(1080),
            Resolution::P720 => Some(720),
            Resolution::P480 => Some(480),
        }
    }
}

/// The written size for a picture drawn at `w`×`h` with its short side made `short` (even sides,
/// the aspect kept).
pub fn resized(w: u32, h: u32, short: u32) -> (u32, u32) {
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let even = |v: f64| (((v / 2.0).round() as u32).saturating_mul(2)).clamp(2, 16_384);
    let s = f64::from(short);
    if w <= h { (even(s), even(s * h / w)) } else { (even(s * w / h), even(s)) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Low,
    Recommended,
    High,
}

impl Quality {
    pub const ALL: [Quality; 3] = [Quality::Low, Quality::Recommended, Quality::High];
    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "Low",
            Quality::Recommended => "Recommended",
            Quality::High => "High",
        }
    }
    fn key(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Recommended => "recommended",
            Quality::High => "high",
        }
    }
}

/// Frame rates offered besides Original.
pub const EXPORT_RATES: [u32; 3] = [24, 30, 60];

/// Platform presets: they set the format, size, frame rate, quality and loudness together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Custom,
    YouTube,
    Shorts,
    Instagram,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Custom, Preset::YouTube, Preset::Shorts, Preset::Instagram];
    pub fn label(self) -> &'static str {
        match self {
            Preset::Custom => "None",
            Preset::YouTube => "YouTube 1080p",
            Preset::Shorts => "Shorts / TikTok / Reels (9:16)",
            Preset::Instagram => "Instagram",
        }
    }
}

/// The Loudness choices (`loudness` param, label).
const EXPORT_LOUDNESS: [(&str, &str); 3] = [("off", "Off"), ("streaming", "−14 LUFS (streaming)"), ("podcast", "−16 LUFS (podcast)")];
/// Key frame spacing choices in seconds (0: automatic, every 2 s).
const KEYFRAME_SECONDS: [u32; 4] = [0, 1, 5, 10];

/// The window's state: the sequence, what the user chose, and the export it started.
#[derive(Clone, Debug)]
pub(super) struct ExportDraft {
    pub(super) comp: u64,
    /// The file name exactly as the user typed it (without the folder; [`export_path`] trims it);
    /// `None`: the sequence's name.
    pub(super) name: Option<String>,
    /// The folder exactly as the user typed it, or picked; `None`: the default one.
    pub(super) folder: Option<String>,
    pub(super) format: ExportFormat,
    pub(super) resolution: Resolution,
    /// `None`: the sequence's own frame rate.
    pub(super) fps: Option<u32>,
    pub(super) quality: Quality,
    /// Export the work area instead of the whole sequence.
    pub(super) work_area: bool,
    /// Use GPU encoder (`encoder: auto`, NVENC when the card can; else software).
    pub(super) gpu: bool,
    pub(super) preset: Preset,
    /// Advanced: a set bitrate in Mbit/s instead of the Quality's.
    pub(super) bitrate_mbps: Option<f64>,
    /// Advanced: seconds between key frames (0: automatic).
    pub(super) keyframe_s: u32,
    pub(super) sample_rate: u32,
    pub(super) mono: bool,
    /// Output Module ▸ Loudness (`renderQueue.setOutputModule`'s `loudness`).
    pub(super) loudness: &'static str,
    /// Advanced: AI upscale on export (0: off, 2 or 4).
    pub(super) ai_upscale: u8,
    pub(super) chapters: ChapterMode,
    /// The folder of the last export this session (used while the project is unsaved).
    last_dir: Option<String>,
    /// Hollistic: the offline footage files the user agreed to export as black (Export again).
    missing_ok: Vec<String>,
    /// The queue item Export started: the window shows its progress.
    pub(super) running: Option<u64>,
    /// Why the render didn't start (the item stays in the queue).
    start_error: Option<String>,
}

impl ExportDraft {
    fn new(comp: u64, format: ExportFormat) -> Self {
        ExportDraft {
            comp,
            name: None,
            folder: None,
            format,
            resolution: Resolution::Original,
            fps: None,
            quality: Quality::Recommended,
            work_area: false,
            gpu: true,
            preset: Preset::Custom,
            bitrate_mbps: None,
            keyframe_s: 0,
            sample_rate: 48_000,
            mono: false,
            loudness: "off",
            ai_upscale: 0,
            chapters: ChapterMode::default(),
            last_dir: None,
            missing_ok: vec![],
            running: None,
            start_error: None,
        }
    }

    /// The choices the window remembers for the next export (not the sequence, name or range).
    fn remember_into(&self, next: &mut ExportDraft) {
        next.format = self.format;
        next.resolution = self.resolution;
        next.fps = self.fps;
        next.quality = self.quality;
        next.gpu = self.gpu;
        next.preset = self.preset;
        next.bitrate_mbps = self.bitrate_mbps;
        next.keyframe_s = self.keyframe_s;
        next.sample_rate = self.sample_rate;
        next.mono = self.mono;
        next.loudness = self.loudness;
        next.ai_upscale = self.ai_upscale;
        next.chapters = self.chapters;
        next.folder = self.folder.clone().filter(|f| !f.trim().is_empty());
    }

    /// Apply a platform preset.
    pub(super) fn apply_preset(&mut self, p: Preset) {
        self.preset = p;
        let (res, fps) = match p {
            Preset::Custom => return,
            Preset::YouTube => (Resolution::P1080, None),
            Preset::Shorts | Preset::Instagram => (Resolution::P1080, Some(30)),
        };
        self.format = ExportFormat::H264;
        self.resolution = res;
        self.fps = fps;
        self.quality = Quality::Recommended;
        self.bitrate_mbps = None;
        self.loudness = "streaming";
    }
}

/// Hollistic: the offline footage files sequence `comp` shows in the range Export writes (the
/// whole sequence or its work area), which the export would render black.
pub fn export_missing_footage(session: &effectcraft_engine::Session, comp: u64, work_area: bool) -> Vec<String> {
    let Some(c) = session.project.comp(ItemId(comp)) else { return vec![] };
    let (a, b) = if work_area { c.work_area } else { (effectcraft_engine::time::Tick::ZERO, c.duration) };
    session.missing_footage_in(ItemId(comp), a, b)
}

/// The Render Settings and Output Module the export will have: the Movie defaults with the
/// window's choices, as `run_export`'s commands set them. `None` when the sequence is gone.
pub(super) fn planned(session: &effectcraft_engine::Session, d: &ExportDraft) -> Option<(RenderSettings, OutputModule)> {
    let templates = &session.project.render_templates;
    let mut rs = templates.default_render_settings(TemplateSlot::Movie);
    rs.time_span = if d.work_area { TimeSpan::WorkArea } else { TimeSpan::LengthOfComp };
    if let Some(f) = d.fps {
        rs.frame_rate = Some(effectcraft_engine::time::FrameRate::from_f64(f64::from(f)));
    }
    if d.ai_upscale > 1 {
        rs.ai_upscale = Some(OutputUpscale { model: effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL.to_string(), factor: d.ai_upscale });
    }
    let mut om = templates.default_output_module(TemplateSlot::Movie);
    om.set_format(d.format.output());
    let params = module_params(session, d)?;
    om.resize.enabled = params.resize.is_some();
    if let Some((w, h)) = params.resize {
        (om.resize.width, om.resize.height, om.resize.lock_aspect) = (w, h, false);
    }
    match params.rate {
        Rate::Auto => om.bitrate_auto = true,
        Rate::Kbps(k) => (om.bitrate_kbps, om.bitrate_auto) = (k, false),
        Rate::WebmKbps(k) => (om.bitrate_kbps, om.webm_bitrate) = (k, true),
        Rate::Quality(q) => (om.quality, om.codec.quality, om.webm_bitrate) = (q, q, false),
        Rate::ProRes(_) | Rate::None => {}
    }
    om.audio_sample_rate = d.sample_rate;
    om.audio_channels = if d.mono { 1 } else { 2 };
    om.keyframe_interval = params.keyframes;
    Some((rs, om))
}

/// How the Quality (or Advanced ▸ Bitrate) reaches the file.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rate {
    /// H.264 / HEVC bitrate from the size and frame rate.
    Auto,
    /// H.264 / HEVC set bitrate.
    Kbps(u32),
    /// WebM set bitrate.
    WebmKbps(u32),
    /// WebM constant quality (1-100).
    Quality(u8),
    /// ProRes flavour (`proresProfile`).
    ProRes(&'static str),
    None,
}

struct ModuleParams {
    resize: Option<(u32, u32)>,
    rate: Rate,
    /// Frames between key frames (0: automatic).
    keyframes: u32,
}

/// The size, rate control and key frames the window's choices give for sequence `d.comp`.
fn module_params(session: &effectcraft_engine::Session, d: &ExportDraft) -> Option<ModuleParams> {
    let c = session.project.comp(ItemId(d.comp))?;
    let mut rs = session.project.render_templates.default_render_settings(TemplateSlot::Movie);
    if let Some(f) = d.fps {
        rs.frame_rate = Some(effectcraft_engine::time::FrameRate::from_f64(f64::from(f)));
    }
    if d.ai_upscale > 1 {
        rs.ai_upscale = Some(OutputUpscale { model: effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL.to_string(), factor: d.ai_upscale });
    }
    let (w, h) = rs.output_size(c);
    let fps = rs.rate(c).as_f64();
    let resize = match (d.format.has_video(), d.resolution.short_side()) {
        (true, Some(s)) => Some(resized(w, h, s)).filter(|r| *r != d.format.output().coded_size(w, h)),
        _ => None,
    };
    let (ow, oh) = resize.unwrap_or((w, h));
    let rate = match d.format {
        ExportFormat::H264 | ExportFormat::Hevc => match (d.bitrate_mbps, d.quality) {
            (Some(m), _) => Rate::Kbps((m * 1000.0).round().clamp(50.0, 500_000.0) as u32),
            (None, Quality::Recommended) => Rate::Auto,
            (None, q) => {
                let auto = OutputModule { format: d.format.output(), bitrate_auto: true, ..Default::default() }.effective_bitrate_kbps(ow, oh, fps);
                let k = if q == Quality::Low { f64::from(auto) * 0.5 } else { f64::from(auto) * 2.0 };
                Rate::Kbps(k.round().clamp(50.0, 500_000.0) as u32)
            }
        },
        ExportFormat::WebM => match (d.bitrate_mbps, d.quality) {
            (Some(m), _) => Rate::WebmKbps((m * 1000.0).round().clamp(50.0, 500_000.0) as u32),
            (None, Quality::Low) => Rate::Quality(70),
            (None, Quality::Recommended) => Rate::Quality(90),
            (None, Quality::High) => Rate::Quality(97),
        },
        ExportFormat::ProRes => Rate::ProRes(match d.quality {
            Quality::Low => "lt",
            Quality::Recommended => "hq",
            Quality::High => "4444",
        }),
        ExportFormat::Gif | ExportFormat::Audio => Rate::None,
    };
    let keyframes = if d.format.has_bitrate() { (f64::from(d.keyframe_s) * fps).round().clamp(0.0, 100_000.0) as u32 } else { 0 };
    Some(ModuleParams { resize, rate, keyframes })
}

/// `renderQueue.add`'s parameters: the sequence, the range, the frame rate and AI upscale.
pub(super) fn export_add_params(d: &ExportDraft) -> Value {
    let mut p = json!({"comp": d.comp, "timeSpan": if d.work_area { "workArea" } else { "lengthOfComp" }});
    if let (Some(f), true) = (d.fps, d.format.has_video()) {
        p["frameRate"] = json!(f);
    }
    if d.ai_upscale > 1 && d.format.has_video() {
        p["aiUpscale"] = json!(effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL);
        p["aiUpscaleFactor"] = json!(d.ai_upscale);
    }
    p
}

/// `renderQueue.setOutputModule`'s parameters for item `item`.
pub(super) fn export_output_params(session: &effectcraft_engine::Session, d: &ExportDraft, item: u64) -> Option<Value> {
    let m = module_params(session, d)?;
    let mut p = json!({
        "item": item,
        "format": d.format.key(),
        // Always sent, so the module always changes ("nothing to change" is an error).
        "encoder": if d.gpu { "auto" } else { "software" },
        "resize": match m.resize {
            Some((w, h)) => json!({"width": w, "height": h, "lockAspect": false}),
            None => json!(false),
        },
    });
    match m.rate {
        Rate::Auto => p["bitrate"] = json!("auto"),
        Rate::Kbps(k) => p["bitrate"] = json!(k),
        Rate::WebmKbps(k) => {
            p["webmBitrate"] = json!(true);
            p["bitrate"] = json!(k);
        }
        Rate::Quality(q) => {
            p["webmBitrate"] = json!(false);
            p["quality"] = json!(q);
        }
        Rate::ProRes(profile) => p["proresProfile"] = json!(profile),
        Rate::None => {}
    }
    if d.format.has_bitrate() {
        p["keyframeInterval"] = json!(m.keyframes);
    }
    if d.format.has_audio() {
        p["loudness"] = json!(d.loudness);
        p["audioChannels"] = json!(if d.mono { "mono" } else { "stereo" });
        if d.format != ExportFormat::WebM {
            p["sampleRate"] = json!(d.sample_rate);
        }
    }
    if d.format.has_chapters() {
        p["chapters"] = json!(match d.chapters {
            ChapterMode::Off => "off",
            ChapterMode::ChapterMarkers => "chapterMarkers",
            ChapterMode::AllMarkers => "allMarkers",
        });
    }
    Some(p)
}

/// The summary line, e.g. "1920x1080, 30 fps, 0:01:04:00, H.264 + AAC":
/// the size written, the frame rate, the length exported and the codec with its sound. `None` when
/// the sequence is gone.
pub fn export_summary_of(session: &effectcraft_engine::Session, rs: &RenderSettings, m: &OutputModule, comp: u64) -> Option<String> {
    let c = session.project.comp(ItemId(comp))?;
    let rate = rs.rate(c);
    let frames = i64::try_from(rs.frame_count(c)).unwrap_or(i64::MAX);
    let length = effectcraft_engine::time::format_timecode_ae(frames, rate, false);
    let fps = format!("{:.3}", rate.as_f64()).trim_end_matches('0').trim_end_matches('.').to_string();
    let audible = audible(session, m, comp);
    if m.format.is_audio_only() {
        return Some(format!("{length}, WAV, {} kHz", f64::from(m.audio_sample_rate) / 1000.0));
    }
    let (w, h) = m.output_size(c, rs);
    let video = match m.format {
        OutputFormat::H264 => "H.264".to_string(),
        OutputFormat::Hevc => "HEVC".to_string(),
        OutputFormat::Av1 => "AV1".to_string(),
        OutputFormat::ProRes => "ProRes".to_string(),
        OutputFormat::WebM => format!("WebM {}", m.webm_codec.label()), // Its label names Opus too
        other => other.label().to_string(),
    };
    let sound = if !audible || !m.format.supports_audio() {
        ""
    } else {
        match m.format {
            OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 => " + AAC",
            OutputFormat::WebM => " + Opus",
            _ => " + PCM",
        }
    };
    Some(format!("{w}x{h}, {fps} fps, {length}, {video}{sound}"))
}

/// Auto writes sound only when the sequence has some (the exporter's `wants_audio`).
fn audible(session: &effectcraft_engine::Session, m: &OutputModule, comp: u64) -> bool {
    m.format.is_audio_only()
        || match m.audio {
            AudioOutput::On => true,
            AudioOutput::Off => false,
            AudioOutput::Auto => effectcraft_engine::render::audio::comp_has_audio(&session.project, ItemId(comp)),
        }
}

/// "About 24 MB", or `None` when the size can't be known beforehand (constant quality, ProRes, GIF).
pub(super) fn estimated_size(session: &effectcraft_engine::Session, rs: &RenderSettings, m: &OutputModule, comp: u64) -> Option<String> {
    let c = session.project.comp(ItemId(comp))?;
    let (w, h) = m.output_size(c, rs);
    let fps = rs.rate(c).as_f64();
    let (a, b) = rs.span(c);
    let seconds = (b.seconds() - a.seconds()).max(0.0);
    let sound = audible(session, m, comp) && m.format.supports_audio();
    let bytes = crate::panels::render_queue::estimated_bytes(m, (w, h, fps), rs.frame_count(c), seconds, sound)?;
    Some(crate::panels::render_queue::size_text(bytes))
}

/// Where the previous export of this session went.
fn last_export_dir_id() -> egui::Id {
    egui::Id::unique("edit-export-last-dir")
}

/// The choices of the last export this session.
fn last_choices_id() -> egui::Id {
    egui::Id::unique("edit-export-last-choices")
}

/// `default` (the Render Queue's path: the project's folder, else the home folder)
/// moved into the folder of the last export when the project isn't saved yet.
pub(super) fn default_in_last_dir(default: &str, project_saved: bool, last_dir: Option<&str>) -> String {
    let (Some(dir), false) = (last_dir.filter(|d| !d.is_empty()), project_saved) else { return default.to_string() };
    match std::path::Path::new(default).file_name() {
        Some(name) => std::path::Path::new(dir).join(name).to_string_lossy().into_owned(),
        None => default.to_string(),
    }
}

/// The default path has a folder of its own (the saved project's, or
/// Settings ▸ Export ▸ Default Output Folder), which the last export's folder doesn't replace.
pub(super) fn export_has_own_folder(session: &effectcraft_engine::Session) -> bool {
    session.path.is_some() || !session.prefs.export.default_output_folder.trim().is_empty()
}

fn export_id() -> egui::Id {
    egui::Id::unique("edit-export-dialog")
}

/// Hollistic: whether the Export window is open (`ui.inspect` reports it as the open dialog; it
/// lives in egui memory, not in `app.dialog`).
pub fn export_dialog_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<ExportDraft>(export_id()).is_some())
}

/// Open the Export window for sequence (or composition) `comp`, with the choices of the last
/// export this session. While an export renders, the window shows its progress instead.
pub fn open_export(session: &effectcraft_engine::Session, ctx: &egui::Context, comp: u64) {
    let template = session.project.render_templates.default_name(TemplateKind::OutputModule, TemplateSlot::Movie);
    let format = ExportFormat::of(session.project.render_templates.output_module(&template).map_or(OutputFormat::H264, |m| m.format));
    // Read before `data_mut`; `ctx.data` inside it waits on its own lock (the app hung).
    let (last_dir, last) = ctx.data(|d| (d.get_temp::<String>(last_export_dir_id()), d.get_temp::<ExportDraft>(last_choices_id())));
    let mut draft = ExportDraft::new(comp, format);
    if let Some(l) = &last {
        l.remember_into(&mut draft);
    }
    draft.last_dir = last_dir;
    if session.is_rendering() {
        draft.running = session.render_progress().and_then(|p| p.current).or(last.and_then(|l| l.running));
    }
    ctx.data_mut(|d| d.insert_temp(export_id(), draft));
}

/// Where Export writes by default: what the Render Queue resolves for a new item of the sequence
/// with `template` (the project's folder, else `~/Movies`, else the home folder).
pub(super) fn export_default_path(session: &effectcraft_engine::Session, comp: u64, template: &str) -> String {
    let templates = &session.project.render_templates;
    let mut item = RenderQueueItem::new(0, ItemId(comp));
    item.output = templates.output_module(template).unwrap_or_else(|| templates.default_output_module(TemplateSlot::Movie));
    session.resolve_output(&item).unwrap_or_default()
}

/// The path the item gets without a Save to choice: the default for the window's format.
fn format_default_path(session: &effectcraft_engine::Session, d: &ExportDraft) -> String {
    let template = session.project.render_templates.default_name(TemplateKind::OutputModule, TemplateSlot::Movie);
    d.format.output().with_extension(&export_default_path(session, d.comp, &template))
}

/// The typed name as a file name: Windows takes no `< > : " / \\ | ? *` in one, nor a dot or space at
/// its end (the video was rendered whole, and failed when the file was put in place).
fn file_name_of(typed: &str) -> String {
    let name: String =
        typed.chars().map(|c| if c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') { '-' } else { c }).collect();
    name.trim().trim_end_matches(['.', ' ']).to_string()
}

/// The file the export writes: the typed folder and name (or the defaults) with the format's extension.
pub(super) fn export_path(session: &effectcraft_engine::Session, d: &ExportDraft) -> String {
    let default = default_in_last_dir(&format_default_path(session, d), export_has_own_folder(session), d.last_dir.as_deref());
    let path = std::path::Path::new(&default);
    let mut folder = d
        .folder
        .as_deref()
        .map(|f| f.trim().to_string())
        .filter(|f| !f.is_empty())
        .unwrap_or_else(|| path.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default());
    let name = d
        .name
        .clone()
        .map(|n| file_name_of(&n))
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    // `D:` alone is the drive's current folder, not the drive.
    if cfg!(windows) && folder.len() == 2 && folder.ends_with(':') {
        folder.push('\\');
    }
    let joined = if folder.is_empty() { name } else { std::path::Path::new(&folder).join(name).to_string_lossy().into_owned() };
    d.format.output().with_extension(&joined)
}

/// Whether Quality decides the file's size: not with a bitrate set by hand, which a format that has
/// none (ProRes) ignores, even when one is remembered from the last export.
pub(super) fn quality_applies(format: ExportFormat, bitrate_mbps: Option<f64>) -> bool {
    format.has_quality() && (bitrate_mbps.is_none() || !format.has_bitrate())
}

/// The names of the offline media, the first few of a long list.
fn missing_names(names: &[String]) -> String {
    const SHOWN: usize = 4;
    match names.get(..SHOWN) {
        Some(first) if names.len() > SHOWN => format!("{} + {}", first.join(", "), names.len() - SHOWN),
        _ => names.join(", "),
    }
}

/// A path with the platform's separators.
fn native(path: &str) -> String {
    if cfg!(windows) { path.replace('/', "\\") } else { path.to_string() }
}

/// Queue the sequence, apply the window's choices and start rendering in the background. The
/// timeline stays in view. A failed choice takes the item out again. Returns the item, and why the
/// render didn't start when it didn't (the item then waits in the queue).
pub(super) fn run_export(session: &mut effectcraft_engine::Session, draft: &ExportDraft) -> Result<(u64, Option<String>), String> {
    let added = session.execute("renderQueue.add", export_add_params(draft)).map_err(|e| e.to_string())?;
    let item = added.get("item").and_then(Value::as_u64).ok_or("Export: the Render Queue returned no item")?;
    let mut setup = || -> Result<(), String> {
        let p = export_output_params(session, draft, item).ok_or("The sequence is gone")?;
        session.execute("renderQueue.setOutputModule", p).map_err(|e| e.to_string())?;
        let path = export_path(session, draft);
        // Only a choice that differs from the queue's own path is sent (that one
        // avoids writing over the sequence's own footage).
        if path != format_default_path(session, draft) {
            session.execute("renderQueue.setOutput", json!({"item": item, "path": path})).map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    if let Err(e) = setup() {
        let _ = session.execute("renderQueue.remove", json!({"item": item}));
        return Err(e);
    }
    let started = session.execute("renderQueue.render", json!({"wait": false})).err().map(|e| e.to_string());
    Ok((item, started))
}

/// A row of choices as buttons; each registers `<id>.<key>`.
fn choice_row<T: Copy + PartialEq>(app: &mut EffectcraftApp, ui: &mut egui::Ui, id: &str, cur: &mut T, list: &[(T, &str, &str)], enabled: bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_enabled_ui(enabled, |ui| {
            for (v, key, label) in list {
                let r = ui.selectable_label(*cur == *v, crate::i18n::tr(label));
                app.auto.add(&format!("{id}.{key}"), r.rect, label);
                if r.clicked() && *cur != *v {
                    *cur = *v;
                    changed = true;
                }
            }
        });
    });
    changed
}

/// A drop-down list; registers `id`.
fn combo<T: Copy + PartialEq>(app: &mut EffectcraftApp, ui: &mut egui::Ui, id: &str, label: &str, cur: &mut T, list: &[(T, String)], enabled: bool) -> bool {
    let mut changed = false;
    let shown = list.iter().find(|(v, _)| v == cur).map_or(String::new(), |(_, l)| l.clone());
    let r = ui.add_enabled_ui(enabled, |ui| {
        craft_ui::ComboBox::from_id_salt(id).selected_text(shown.clone()).width(300.0).show_ui(ui, |ui| {
            for (v, l) in list {
                if ui.selectable_label(cur == v, l).clicked() && cur != v {
                    *cur = *v;
                    changed = true;
                }
            }
        })
    });
    app.auto.add(id, r.inner.response.rect, label);
    changed
}

/// The Export window (drawn while open).
pub(super) fn export_dialog(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let list_open = crate::widgets::any_menu_open(ctx);
    let Some(mut draft) = ctx.data(|d| d.get_temp::<ExportDraft>(export_id())) else { return };
    // The sequence went away under the window (another project opened).
    if app.session.project.comp(ItemId(draft.comp)).is_none() {
        ctx.data_mut(|d| d.remove::<ExportDraft>(export_id()));
        return;
    }
    if let Some(item) = draft.running {
        progress_dialog(app, ctx, draft, item, list_open);
        return;
    }
    let t = app.tokens;
    let others = app.session.project.render_queue.iter().filter(|i| i.is_queued()).count();
    let path = export_path(&app.session, &draft);
    let (folder_now, name_now) = {
        let p = std::path::Path::new(&path);
        (
            native(&p.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()),
            p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        )
    };
    // The fields show what was typed as it is: shown from the finished path, a space, an emptied
    // field or a closing slash was gone again on the next frame.
    let (name_shown, folder_shown) = (draft.name.clone().unwrap_or_else(|| name_now.clone()), draft.folder.clone().unwrap_or_else(|| folder_now.clone()));
    let (mut name_text, mut folder_text) = (name_shown.clone(), folder_shown.clone());
    let can_browse = app.hooks.pick_save_file.is_some() || app.hooks.pick_save.is_some();
    let (mut browse, mut typing, mut open_queue, mut clicked_ok) = (false, false, false, false);
    let mut done: Option<bool> = None;
    let plan = planned(&app.session, &draft);
    let summary = plan.as_ref().and_then(|(rs, m)| export_summary_of(&app.session, rs, m, draft.comp));
    let size = plan.as_ref().and_then(|(rs, m)| estimated_size(&app.session, rs, m, draft.comp));
    let vertical = app.session.project.comp(ItemId(draft.comp)).is_some_and(|c| c.height > c.width);
    let before = (draft.format, draft.resolution, draft.fps, draft.quality, draft.loudness);
    let height = if draft.missing_ok.is_empty() { 560.0 } else { 610.0 };
    super::dialogs::modal_fit(ctx, "Export", vec2(580.0, height), &t, |ui, height| {
        // The buttons (and the question they answer) stay in view under the settings.
        let (mut body, body_h) = super::dialogs::above_footer(ui, height, |foot| {
            foot.horizontal(|ui| {
                let go = ui.add(egui::Button::new(egui::RichText::new(crate::i18n::tr("Export")).strong()).fill(t.accent).min_size(vec2(100.0, 28.0)));
                app.auto.add("edit.export.ok", go.rect, "Export");
                clicked_ok = go.clicked();
                let cancel = ui.add(egui::Button::new(crate::i18n::tr("Cancel")).min_size(vec2(90.0, 28.0)));
                app.auto.add("edit.export.cancel", cancel.rect, "Cancel");
                if cancel.clicked() || (ui.input(|i| i.key_pressed(egui::Key::Escape)) && !list_open) {
                    done = Some(false);
                }
                // Hollistic: the Render Queue is no longer a tab; it opens from here.
                let q = ui.link(crate::i18n::tr("Open queue"));
                app.auto.add("edit.export.openQueue", q.rect, "Open queue");
                open_queue = q.clicked();
            });
            // Hollistic: offline footage, asked about before anything is written.
            if !draft.missing_ok.is_empty() {
                foot.add_space(6.0);
                let line =
                    crate::i18n::tr_args("Missing media will export as black: {}. Click Export again to export anyway.", &[&missing_names(&draft.missing_ok)]);
                let r = foot.add(egui::Label::new(egui::RichText::new(&line).color(t.warning)).wrap());
                app.auto.add("edit.export.missingFootage", r.rect, &line);
            }
        });
        body.vertical(|ui| {
            egui::ScrollArea::vertical().id_salt("edit-export-scroll").max_height(body_h).auto_shrink([false, false]).show(ui, |ui| {
                ui.set_width(ui.available_width() - 12.0);
                // What is about to be written.
                if let Some(line) = &summary {
                    let r = ui.label(egui::RichText::new(line).color(t.text));
                    app.auto.add("edit.export.summary", r.rect, line);
                }
                let est = match &size {
                    Some(s) => crate::i18n::tr_args("Estimated size: about {}", &[s]),
                    None => crate::i18n::tr("Estimated size: depends on the picture").to_string(),
                };
                let r = ui.label(egui::RichText::new(&est).color(t.text_dim));
                app.auto.add("edit.export.size", r.rect, &est);
                ui.add_space(8.0);
                egui::Grid::new("edit-export-grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label(crate::i18n::tr("Name"));
                    let r = ui.add(egui::TextEdit::singleline(&mut name_text).hint_text(name_now.as_str()).desired_width(300.0));
                    typing |= r.has_focus();
                    app.auto.add("edit.export.name", r.rect, "Name");
                    ui.end_row();
                    let safe = file_name_of(&name_text);
                    if !safe.is_empty() && safe != name_text.trim() {
                        ui.label("");
                        let line = crate::i18n::tr_args("Saved as “{}”: file names can't have all of those characters.", &[&safe]);
                        let r = ui.label(egui::RichText::new(&line).size(11.0).color(t.text_dim));
                        app.auto.add("edit.export.nameNote", r.rect, &line);
                        ui.end_row();
                    }
                    ui.label(crate::i18n::tr("Save to"));
                    ui.horizontal(|ui| {
                        let r = ui.add(egui::TextEdit::singleline(&mut folder_text).hint_text(folder_now.as_str()).desired_width(if can_browse {
                            230.0
                        } else {
                            300.0
                        }));
                        typing |= r.has_focus();
                        app.auto.add("edit.export.path", r.rect, "Save to");
                        if can_browse {
                            let b = ui.button(crate::i18n::tr("Browse…"));
                            app.auto.add("edit.export.browse", b.rect, "Browse");
                            browse = b.clicked();
                        }
                    });
                    ui.end_row();
                    ui.label(crate::i18n::tr("Preset"));
                    let mut preset = draft.preset;
                    let list: Vec<(Preset, String)> = Preset::ALL.iter().map(|p| (*p, crate::i18n::tr(p.label()).to_string())).collect();
                    if combo(app, ui, "edit.export.preset", "Preset", &mut preset, &list, true) {
                        draft.apply_preset(preset);
                    }
                    ui.end_row();
                    // Hollistic: plain wording ("Output Module" is After Effects' name for the file settings).
                    ui.label(crate::i18n::tr("Format"));
                    let list: Vec<(ExportFormat, String)> = ExportFormat::ALL.iter().map(|f| (*f, crate::i18n::tr(f.label()).to_string())).collect();
                    combo(app, ui, "edit.export.format", "Format", &mut draft.format, &list, true);
                    ui.end_row();
                    let video = draft.format.has_video();
                    ui.label(crate::i18n::tr("Resolution"));
                    let list: Vec<(Resolution, &str, &str)> = Resolution::ALL.iter().map(|r| (*r, r.label(), r.label())).collect();
                    choice_row(app, ui, "edit.export.res", &mut draft.resolution, &list, video);
                    ui.end_row();
                    ui.label(crate::i18n::tr("Frame rate"));
                    let keys = ["original", "24", "30", "60"];
                    let labels = ["Original", "24", "30", "60"];
                    let values = [None, Some(EXPORT_RATES[0]), Some(EXPORT_RATES[1]), Some(EXPORT_RATES[2])];
                    let list: Vec<(Option<u32>, &str, &str)> = values.iter().zip(keys).zip(labels).map(|((v, k), l)| (*v, k, l)).collect();
                    choice_row(app, ui, "edit.export.fps", &mut draft.fps, &list, video);
                    ui.end_row();
                    ui.label(crate::i18n::tr("Quality"));
                    let list: Vec<(Quality, &str, &str)> = Quality::ALL.iter().map(|q| (*q, q.key(), q.label())).collect();
                    let quality_on = quality_applies(draft.format, draft.bitrate_mbps);
                    choice_row(app, ui, "edit.export.quality", &mut draft.quality, &list, quality_on);
                    ui.end_row();
                    // The whole sequence or its work area.
                    ui.label(crate::i18n::tr("Range"));
                    ui.horizontal(|ui| {
                        let a = ui.radio_value(&mut draft.work_area, false, crate::i18n::tr("Whole video"));
                        app.auto.add("edit.export.rangeWhole", a.rect, "Whole video");
                        let b = ui.radio_value(&mut draft.work_area, true, crate::i18n::tr("Marked range"));
                        app.auto.add("edit.export.rangeWorkArea", b.rect, "Marked range");
                    });
                    ui.end_row();
                    ui.label("");
                    let gpu_on = matches!(draft.format, ExportFormat::H264 | ExportFormat::Hevc);
                    // Without an NVIDIA card there is no such encoder: shown off, the choice kept.
                    let none = crate::panels::addons::no_nvidia(ui.ctx());
                    let mut off = false;
                    let (value, text) =
                        if none { (&mut off, "Use GPU encoder (needs an NVIDIA graphics card)") } else { (&mut draft.gpu, "Use GPU encoder (faster)") };
                    let r = ui.add_enabled(gpu_on && !none, egui::Checkbox::new(value, crate::i18n::tr(text)));
                    let r =
                        r.on_hover_text(crate::i18n::tr("Uses the graphics card's video encoder when it has one; otherwise the export uses the processor."));
                    app.auto.add("edit.export.gpu", r.rect, "Use GPU encoder");
                    ui.end_row();
                });
                if draft.preset == Preset::Shorts && !vertical {
                    ui.add_space(4.0);
                    let line =
                        crate::i18n::tr("This video isn't vertical. Click Make vertical on the timeline's toolbar to make a 9:16 copy, then export that.");
                    let r = ui.add(egui::Label::new(egui::RichText::new(line).color(t.warning)).wrap());
                    app.auto.add("edit.export.notVertical", r.rect, line);
                }
                ui.add_space(6.0);
                let adv = egui::CollapsingHeader::new(crate::i18n::tr("Advanced")).id_salt("edit-export-advanced").default_open(false).show(ui, |ui| {
                    advanced(app, ui, &mut draft);
                });
                app.auto.add("edit.export.advanced", adv.header_response.rect, "Advanced");
                if others > 0 {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(crate::i18n::tr_args("Also exports {} other waiting items", &[&others])).color(t.text_dim));
                }
            });
        });
        if clicked_ok || (!typing && done.is_none() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
            done = Some(true);
        }
    });
    // A change by hand after a preset leaves the preset.
    if draft.preset != Preset::Custom && before != (draft.format, draft.resolution, draft.fps, draft.quality, draft.loudness) {
        let mut probe = draft.clone();
        probe.apply_preset(draft.preset);
        if (probe.format, probe.resolution, probe.fps, probe.quality, probe.loudness)
            != (draft.format, draft.resolution, draft.fps, draft.quality, draft.loudness)
        {
            draft.preset = Preset::Custom;
        }
    }
    if name_text != name_shown {
        draft.name = Some(name_text);
    }
    if folder_text != folder_shown {
        draft.folder = Some(folder_text);
    }
    if browse && let Some(Some(picked)) = app.hooks.save_dialog(&path) {
        let p = std::path::Path::new(&picked);
        draft.folder = p.parent().map(|d| native(&d.to_string_lossy()));
        draft.name = p.file_stem().map(|s| s.to_string_lossy().into_owned());
        if let Some(f) =
            OutputFormat::from_path(&picked).filter(|f| ExportFormat::of(*f).output() == *f && *f != draft.format.output() && *f != OutputFormat::H264)
        {
            draft.format = ExportFormat::of(f);
        }
    }
    if open_queue {
        app.show_panel(crate::dock::PanelKind::RenderQueue);
        done = Some(false);
    }
    // Hollistic: the first Export with offline footage in the range shows the files and waits.
    if done == Some(true) {
        let missing = export_missing_footage(&app.session, draft.comp, draft.work_area);
        if !missing.is_empty() && missing != draft.missing_ok {
            draft.missing_ok = missing;
            done = None;
        }
    }
    match done {
        None => {
            ctx.data_mut(|d| d.insert_temp(export_id(), draft));
        }
        Some(false) => {
            ctx.data_mut(|d| d.remove::<ExportDraft>(export_id()));
        }
        Some(true) => {
            let file = export_path(&app.session, &draft);
            match run_export(&mut app.session, &draft) {
                Ok((item, start_error)) => {
                    // The folder used is remembered for the next export.
                    let dir = std::path::Path::new(&file).parent().map(|d| d.to_string_lossy().into_owned());
                    draft.running = Some(item);
                    draft.start_error = start_error;
                    draft.missing_ok.clear();
                    let keep = draft.clone();
                    ctx.data_mut(|m| {
                        if let Some(d) = dir {
                            m.insert_temp(last_export_dir_id(), d);
                        }
                        m.insert_temp(last_choices_id(), keep.clone());
                        m.insert_temp(export_id(), keep);
                    });
                }
                Err(e) => {
                    app.ui.status = e;
                    ctx.data_mut(|d| d.insert_temp(export_id(), draft));
                }
            }
        }
    }
}

/// The Advanced section: bitrate, key frames, sound, AI upscale and chapters.
fn advanced(app: &mut EffectcraftApp, ui: &mut egui::Ui, draft: &mut ExportDraft) {
    egui::Grid::new("edit-export-advanced-grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
        let f = draft.format;
        ui.label(crate::i18n::tr("Bitrate"));
        ui.horizontal(|ui| {
            ui.add_enabled_ui(f.has_bitrate(), |ui| {
                let mut set = draft.bitrate_mbps.is_some();
                let r = ui.checkbox(&mut set, crate::i18n::tr("Set by hand"));
                app.auto.add("edit.export.bitrateSet", r.rect, "Set bitrate by hand");
                if r.changed() {
                    draft.bitrate_mbps = set.then_some(10.0);
                }
                if let Some(m) = draft.bitrate_mbps.as_mut() {
                    let r = ui.add(egui::DragValue::new(m).range(0.1..=500.0).speed(0.1).suffix(" Mbps"));
                    app.auto.add("edit.export.bitrate", r.rect, "Bitrate");
                }
            });
        });
        ui.end_row();
        ui.label(crate::i18n::tr("Key frames"));
        let list: Vec<(u32, String)> = KEYFRAME_SECONDS
            .iter()
            .map(|s| (*s, if *s == 0 { crate::i18n::tr("Automatic").to_string() } else { crate::i18n::tr_args("Every {} s", &[s]) }))
            .collect();
        combo(app, ui, "edit.export.keyframes", "Key frames", &mut draft.keyframe_s, &list, f.has_bitrate());
        ui.end_row();
        let sound = f.has_audio();
        ui.label(crate::i18n::tr("Sample rate"));
        let list = vec![(44_100u32, "44.1 kHz".to_string()), (48_000, "48 kHz".to_string())];
        combo(app, ui, "edit.export.sampleRate", "Sample rate", &mut draft.sample_rate, &list, sound && f != ExportFormat::WebM);
        ui.end_row();
        ui.label(crate::i18n::tr("Channels"));
        let list = vec![(false, crate::i18n::tr("Stereo").to_string()), (true, crate::i18n::tr("Mono").to_string())];
        combo(app, ui, "edit.export.channels", "Channels", &mut draft.mono, &list, sound);
        ui.end_row();
        // Output Module ▸ Loudness.
        ui.label(crate::i18n::tr("Loudness"));
        let list: Vec<(&'static str, String)> = EXPORT_LOUDNESS.iter().map(|(k, l)| (*k, crate::i18n::tr(l).to_string())).collect();
        combo(app, ui, "edit.export.loudness", "Loudness", &mut draft.loudness, &list, sound);
        ui.end_row();
        // Render Settings ▸ AI upscale output.
        ui.label(crate::i18n::tr("AI upscale"));
        let list = vec![(0u8, crate::i18n::tr("Off").to_string()), (2, "2×".to_string()), (4, "4×".to_string())];
        combo(app, ui, "edit.export.aiUpscale", "AI upscale", &mut draft.ai_upscale, &list, f.has_video());
        ui.end_row();
        // Output Module ▸ Chapters.
        ui.label(crate::i18n::tr("Chapters"));
        let list = vec![
            (ChapterMode::Off, crate::i18n::tr("Off").to_string()),
            (ChapterMode::ChapterMarkers, crate::i18n::tr("From chapter markers").to_string()),
            (ChapterMode::AllMarkers, crate::i18n::tr("From all markers").to_string()),
        ];
        combo(app, ui, "edit.export.chapters", "Chapters", &mut draft.chapters, &list, f.has_chapters());
        ui.end_row();
    });
    if draft.ai_upscale > 1 {
        ui.label(
            egui::RichText::new(crate::i18n::tr("AI upscale needs the Upscale add-on (Help ▸ AI Add-ons...) and makes the export much slower."))
                .color(app.tokens.text_dim),
        );
    }
}

/// The window while its export renders, and when it has finished.
fn progress_dialog(app: &mut EffectcraftApp, ctx: &egui::Context, draft: ExportDraft, item: u64, list_open: bool) {
    let t = app.tokens;
    let rendering = app.session.is_rendering();
    let job = app.session.render_progress();
    let paused = rendering && job.as_ref().is_some_and(|j| j.paused);
    let it = app.session.project.render_queue.iter().find(|i| i.id == item).cloned();
    let file = it.as_ref().and_then(|i| app.session.resolve_output(i)).map(|p| native(&p)).unwrap_or_default();
    let (mut hide, mut stop, mut toggle_pause) = (false, false, false);
    super::dialogs::modal(ctx, "Export", vec2(520.0, 230.0), &t, |ui| {
        if !file.is_empty() {
            let r = ui.add(egui::Label::new(egui::RichText::new(&file).color(t.text_dim)).truncate());
            app.auto.add("edit.export.file", r.rect, &file);
            ui.add_space(6.0);
        }
        let line = match (&it, rendering) {
            (_, true) => match job.as_ref().filter(|j| j.current == Some(item)) {
                Some(j) => {
                    let frac = if j.total > 0 { j.done as f32 / j.total as f32 } else { 0.0 };
                    let bar = ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).show_percentage().desired_width(470.0));
                    app.auto.add("edit.export.progress", bar.rect, &format!("{}/{}", j.done, j.total));
                    if j.paused {
                        crate::i18n::tr("Export paused").to_string()
                    } else {
                        match j.remaining {
                            Some(r) if r.is_finite() && r > 0.0 => crate::i18n::tr_args("Exporting… about {} left", &[&crate::panels::render_queue::hms(r)]),
                            _ => crate::i18n::tr("Exporting…").to_string(),
                        }
                    }
                }
                None if paused => crate::i18n::tr("Export paused").to_string(),
                None => crate::i18n::tr("Waiting for other exports to finish…").to_string(),
            },
            (Some(i), false) => match &i.status {
                RenderStatus::Done => effectcraft_engine::render_queue::status_label(&i.status, app.session.render_notes.get(&item)).to_string(),
                RenderStatus::Failed(e) => crate::i18n::tr_args("Export failed: {}", &[e]),
                RenderStatus::UserStopped => crate::i18n::tr("Export stopped").to_string(),
                other => match &draft.start_error {
                    Some(e) => crate::i18n::tr_args("The export didn't start: {}", &[e]),
                    None => effectcraft_engine::render_queue::status_label(other, None).to_string(),
                },
            },
            (None, false) => crate::i18n::tr("The export was taken out of the queue").to_string(),
        };
        let r = ui.add(egui::Label::new(egui::RichText::new(&line).color(t.text)).wrap());
        app.auto.add("edit.export.status", r.rect, &line);
        // Hollistic: "Done with warnings" says what the warnings are.
        if !rendering && let Some(n) = app.session.render_notes.get(&item).filter(|n| n.warning) {
            for note in n.notes.iter().take(4) {
                ui.add(egui::Label::new(egui::RichText::new(note).color(t.warning)).wrap());
            }
        }
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if rendering {
                let pause_label = if paused { crate::i18n::tr("Resume") } else { crate::i18n::tr("Pause") };
                let pause_text = if paused { egui::RichText::new(pause_label).strong() } else { egui::RichText::new(pause_label) };
                let mut pause_btn = egui::Button::new(pause_text).min_size(vec2(90.0, 28.0));
                if paused {
                    pause_btn = pause_btn.fill(t.accent);
                }
                let p_resp = ui.add(pause_btn).on_hover_text(crate::i18n::tr(if paused {
                    "Continue this export"
                } else {
                    "Pause between frames without losing progress"
                }));
                app.auto.add("edit.export.pause", p_resp.rect, pause_label);
                toggle_pause = p_resp.clicked();
                let s = ui.add(egui::Button::new(crate::i18n::tr("Cancel export")).min_size(vec2(110.0, 28.0)));
                app.auto.add("edit.export.stop", s.rect, "Cancel export");
                stop = s.clicked();
                let h = ui
                    .add(egui::Button::new(crate::i18n::tr("Hide")).min_size(vec2(90.0, 28.0)))
                    .on_hover_text(crate::i18n::tr("Keep editing; the Export button shows the progress"));
                app.auto.add("edit.export.hide", h.rect, "Hide");
                hide = h.clicked();
            } else {
                let done = it.as_ref().is_some_and(|i| matches!(i.status, RenderStatus::Done));
                let path = std::path::Path::new(&file);
                if done && !file.is_empty() && !cfg!(target_arch = "wasm32") {
                    // (An image sequence's path is a pattern, not a file: only its folder.)
                    let targets = [
                        ("Open video", "edit.export.openFile", path.is_file().then_some(path)),
                        ("Open folder", "edit.export.openFolder", path.parent().filter(|d| d.is_dir())),
                    ];
                    for (label, id, target) in targets {
                        let Some(target) = target else { continue };
                        let b = ui.add(egui::Button::new(crate::i18n::tr(label)).min_size(vec2(100.0, 28.0)));
                        app.auto.add(id, b.rect, label);
                        if b.clicked() && !crate::open_path::open_path(target) {
                            app.ui.status = crate::i18n::tr_args("Couldn't open {}", &[&target.display()]);
                        }
                    }
                }
                let c = ui.add(egui::Button::new(egui::RichText::new(crate::i18n::tr("Close")).strong()).fill(t.accent).min_size(vec2(100.0, 28.0)));
                app.auto.add("edit.export.close", c.rect, "Close");
                hide = c.clicked();
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) && !list_open {
                hide = true;
            }
        });
    });
    if toggle_pause && let Err(e) = app.session.execute("renderQueue.pause", json!({"paused": !paused})) {
        app.ui.status = e.to_string();
    }
    if stop && let Err(e) = app.session.execute("renderQueue.stop", json!({})) {
        app.ui.status = e.to_string();
    }
    if hide {
        ctx.data_mut(|d| d.remove::<ExportDraft>(export_id()));
    } else {
        ctx.data_mut(|d| d.insert_temp(export_id(), draft));
    }
}

#[cfg(test)]
#[path = "export_tests.rs"]
mod tests;
