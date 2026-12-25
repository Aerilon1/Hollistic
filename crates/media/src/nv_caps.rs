//! What this GPU's NVENC encodes, asked once per process (Turing cards such as the
//! GTX 1660 and RTX 2080 Ti have no AV1 encoder): the Output Module's Encoder row and the Render
//! Queue say so, and an export says why it used the software encoder. The project keeps its
//! NVENC setting (D55): on a GPU with the encoder it is used again.

use effectcraft_project::render_queue::{OutputFormat, VideoEncoder};

/// The deny list's rule (`EFFECTCRAFT_NVCODEC_DENY`, which stands in for an older card): for tests.
#[cfg(windows)]
pub use effectcraft_nvcodec::deny_names;

/// The output format of an NVENC codec named as `effectcraft-nvcodec` names them (`h264`,
/// `hevc`, `av1`).
pub fn format_of(codec: &str) -> Option<OutputFormat> {
    match codec {
        "h264" => Some(OutputFormat::H264),
        "hevc" => Some(OutputFormat::Hevc),
        "av1" => Some(OutputFormat::Av1),
        _ => None,
    }
}

/// Why NVENC can't encode `format` on this GPU (`formats`: what it encodes, `None` = unknown):
/// "this GPU's NVENC has no AV1 encoder". `None` when it can, or isn't known.
/// (nvcodec words it: the export's note says the same.)
pub fn nvenc_missing(format: OutputFormat, formats: Option<&[OutputFormat]>) -> Option<String> {
    let formats = formats?;
    if !VideoEncoder::applies_to(format) || formats.contains(&format) {
        return None;
    }
    #[cfg(windows)]
    {
        use effectcraft_nvcodec::EncCodec;
        EncCodec::ALL.into_iter().find(|c| format_of(c.name()) == Some(format)).map(EncCodec::missing_reason)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
static FORMATS: std::sync::OnceLock<Option<Vec<OutputFormat>>> = std::sync::OnceLock::new();

#[cfg(windows)]
fn probe() -> Option<Vec<OutputFormat>> {
    match effectcraft_nvcodec::encode_codecs() {
        Ok(codecs) => {
            let formats: Vec<OutputFormat> = codecs.iter().filter_map(|c| format_of(c.name())).collect();
            log::info!("NVENC encodes: {}", codecs.iter().map(|c| c.name()).collect::<Vec<_>>().join(", "));
            Some(formats)
        }
        Err(e) => {
            log::info!("NVENC codecs unknown: {e}");
            None
        }
    }
}

/// The formats NVENC encodes on this GPU, asked now if no one has yet (an NVENC session and the
/// driver's codec list: export threads). `None`: no NVENC, or the driver didn't say.
pub fn nvenc_formats() -> Option<Vec<OutputFormat>> {
    #[cfg(windows)]
    {
        FORMATS.get_or_init(probe).clone()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// [`nvenc_formats`] without waiting (the UI): `None` until a background thread has the answer.
pub fn nvenc_formats_now() -> Option<Vec<OutputFormat>> {
    #[cfg(windows)]
    {
        static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if let Some(f) = FORMATS.get() {
            return f.clone();
        }
        if !STARTED.swap(true, std::sync::atomic::Ordering::AcqRel) {
            let _ = std::thread::Builder::new().name("ec-nvenc-caps".into()).spawn(|| {
                FORMATS.get_or_init(probe);
            });
        }
        None
    }
    #[cfg(not(windows))]
    {
        None
    }
}
