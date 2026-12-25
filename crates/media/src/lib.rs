//! Footage import for Hollistic (layer **L3**: it implements `effectcraft_render::FootageSource`).
//!
//! - [`probe`] / [`probe_bytes`]: inspect a file and describe it as an [`effectcraft_project::Footage`]
//!   (video, still, image sequence or audio; size, rate, duration, streams, codec, alpha).
//! - [`MediaPool`]: decodes footage frames on demand into [`effectcraft_raster::Image`]s
//!   (premultiplied f32, sRGB/Rec.709-encoded values, as the compositor expects) with a
//!   memory-budgeted LRU frame cache, one decoder per source, and the decoder kept positioned for
//!   sequential playback. Also audio ([`MediaPool::audio_samples`]) and thumbnails.
//!
//! Video containers (MP4/MOV, Matroska/WebM, MXF OP1a / OP-Atom) and codecs (H.264, HEVC, VP9,
//! AV1, ProRes, DNxHD, MPEG-2, MJPEG; AAC, Opus, PCM, MP3/FLAC/Vorbis) come from FilmCraft's pure-Rust crates (git dependency,
//! pinned). FilmCraft types never leave this crate. Stills use the `image` crate
//! (PNG, JPEG, GIF, WebP, TIFF, BMP, OpenEXR, Targa, Radiance HDR); Photoshop documents (merged image or one layer) come
//! from `effectcraft-psd` and SVG from `effectcraft-svg` (rasterised at any scale).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod aac;
pub mod audio_tracks;
mod compact; // Compact frame-cache entries
mod convert;
pub mod downmix;
mod dpx;
pub mod exr_channels;
mod gif_anim;
pub mod io_count; // What probing and decoding read (perf's import workloads)
mod layered;
pub use layered::vector_doc;
// NVIDIA NVDEC hardware decoding.
#[cfg(windows)]
pub mod nvdec;
// Hollistic: Windows Media Foundation hardware decoding (any GPU).
#[cfg(windows)]
pub mod mfdec;
// What this GPU's NVENC encodes.
pub mod nv_caps;
mod pool;
mod probe;
mod raw_video; // QuickTime uncompressed (`raw `) decode-back
mod reads;
mod stream;
pub mod vfr; // Hollistic: variable-frame-rate movies
mod wav_markers;
mod webp_anim;

/// Video decoder counters (time in decoders, samples decoded, seeks, cache hits), for benchmarks.
pub use filmcraft_codecs::{GopStats, gop_stats};
pub use pool::{DEFAULT_BUDGET, MediaPool, PoolStats, memory_report};
pub use probe::{DEFAULT_SEQUENCE_RATE, probe, probe_bytes, probe_model, probe_noting};

pub use io_count::{IoCounts, io_counts, thread_io_counts};
#[doc(hidden)]
pub use stream::handed_over; // tests

/// Errors from probing or decoding footage.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("I/O error: {0}")]
    Io(String),
    #[error("unsupported media: {0}")]
    Unsupported(String),
    #[error("decode error: {0}")]
    Decode(String),
    /// The read was called off before it finished (see [`effectcraft_render::FootageSource::cancellable`]).
    #[error("cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, MediaError>;

impl MediaError {
    /// What went wrong without the error wrappers it passed through, and whether the media is a
    /// kind this build can't read.
    pub(crate) fn detail(&self) -> (&str, bool) {
        let mut detail = match self {
            MediaError::Io(s) | MediaError::Unsupported(s) | MediaError::Decode(s) => s.as_str(),
            MediaError::Cancelled => "the decode was called off",
        };
        let mut unsupported = matches!(self, MediaError::Unsupported(_));
        while let Some(rest) = ["decode error: ", "unsupported media: ", "unsupported: ", "I/O error: "].iter().find_map(|p| detail.strip_prefix(p)) {
            unsupported |= detail.starts_with("unsupported");
            detail = rest;
        }
        (detail, unsupported)
    }

    /// The error of an import, in plain words with the detail after them.
    pub fn import_message(&self) -> String {
        let (detail, unsupported) = self.detail();
        match self {
            MediaError::Cancelled => "cancelled".into(),
            _ if unsupported => format!("Hollistic can't open this kind of file ({detail})"),
            MediaError::Decode(_) => format!("the file is damaged or incomplete ({detail})"),
            _ => detail.to_string(),
        }
    }
}

impl From<filmcraft_media::MediaError> for MediaError {
    fn from(e: filmcraft_media::MediaError) -> Self {
        use filmcraft_media::MediaError as F;
        match e {
            F::Unsupported(s) => MediaError::Unsupported(s),
            F::Io(s) | F::Offline(s) => MediaError::Io(s),
            F::Cancelled => MediaError::Cancelled,
            other => MediaError::Decode(other.to_string()),
        }
    }
}

/// File extensions recognised as stills.
pub const STILL_EXTENSIONS: &[&str] =
    &["png", "jpg", "jpeg", "gif", "webp", "tif", "tiff", "bmp", "exr", "tga", "hdr", "psd", "psb", "svg", "pdf", "ai", "eps"];
/// File extensions recognised as audio-only files.
pub const AUDIO_EXTENSIONS: &[&str] = filmcraft_media::AUDIO_EXTENSIONS;
pub use effectcraft_project::VIDEO_EXTENSIONS;

/// File extensions recognised as 3D models (Advanced 3D model layers).
pub const MODEL_EXTENSIONS: &[&str] = &["gltf", "glb", "obj", "stl", "fbx"];

/// Whether `path` has an extension we can import.
pub fn is_importable(path: &std::path::Path) -> bool {
    let ext = ext_of(path);
    MODEL_EXTENSIONS.contains(&ext.as_str())
        || STILL_EXTENSIONS.contains(&ext.as_str())
        || AUDIO_EXTENSIONS.contains(&ext.as_str())
        || VIDEO_EXTENSIONS.contains(&ext.as_str())
        || dpx::EXTENSIONS.contains(&ext.as_str())
}

/// A whole file's bytes, refusing anything that isn't a regular file: a project can name
/// `/dev/zero` or a FIFO as footage, and reading those never ends.
pub(crate) fn read_regular_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    read_regular_file_stamped(path).map(|(bytes, _)| bytes)
}

/// [`read_regular_file`] with the file's identity, from the metadata of the open file (no
/// second look at the path).
pub(crate) fn read_regular_file_stamped(path: &std::path::Path) -> std::io::Result<(Vec<u8>, effectcraft_render::reads::FileStamp)> {
    use std::io::Read;
    io_count::note(io_count::Io::Open);
    #[cfg(test)]
    count_open(path);
    let mut file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{} is not a file", path.display())));
    }
    let mut bytes = Vec::new();
    // A sparse file can claim far more than memory: an error, not an abort.
    bytes.try_reserve_exact(usize::try_from(meta.len()).unwrap_or(usize::MAX)).map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
    file.read_to_end(&mut bytes)?;
    Ok((bytes, effectcraft_render::reads::FileStamp::of_metadata(&meta)))
}

#[cfg(test)]
static OPENS: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Count an open of a file (tests: which files a render touched on disk).
#[cfg(test)]
pub(crate) fn count_open(path: &std::path::Path) {
    OPENS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(path.to_path_buf());
}

/// How many times files under `dir` were opened so far (tests).
#[cfg(test)]
pub(crate) fn opens_under(dir: &std::path::Path) -> usize {
    OPENS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().filter(|p| p.starts_with(dir)).count()
}

pub(crate) fn ext_of(path: &std::path::Path) -> String {
    path.extension().and_then(std::ffi::OsStr::to_str).unwrap_or("").to_ascii_lowercase()
}

/// The `image` crate format of a still: from its signature, else from its extension (Targa has
/// no signature; a `.hdr` without the Radiance one then fails with the decoder's own error).
pub(crate) fn still_format(path: &str, bytes: &[u8]) -> Option<image::ImageFormat> {
    if let Ok(fmt) = image::guess_format(bytes) {
        return Some(fmt);
    }
    match ext_of(std::path::Path::new(path)).as_str() {
        "tga" => Some(image::ImageFormat::Tga),
        "hdr" => Some(image::ImageFormat::Hdr),
        _ => None,
    }
}

pub(crate) fn rate_from_fc(r: filmcraft_time::FrameRate) -> effectcraft_time::FrameRate {
    if r.num > 0 && r.den > 0 { effectcraft_time::FrameRate::new(r.num, r.den) } else { effectcraft_time::FrameRate::FPS_30 }
}

pub use effectcraft_render::HardwareDecode;

/// Hollistic: the hardware decoding choice, as its index in [`HardwareDecode::IDS`].
static HW_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Settings ▸ Import ▸ Hardware Decoding, for footage opened from now on: NVIDIA NVDEC and / or
/// Windows Media Foundation (any GPU), each falling back to FilmCraft's decoders per stream (no-op
/// without Windows).
pub fn set_hardware_decoder(mode: HardwareDecode) {
    let i = HardwareDecode::IDS.iter().position(|&id| id == mode.id()).unwrap_or(0);
    HW_MODE.store(i as u8, std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    nvdec::set_enabled(mode != HardwareDecode::Off);
}

/// Hollistic: the hardware decoding choice in force ([`set_hardware_decoder`]).
pub fn hardware_decoder() -> HardwareDecode {
    match HardwareDecode::IDS.get(HW_MODE.load(std::sync::atomic::Ordering::Relaxed) as usize) {
        Some(&"auto") => HardwareDecode::Auto,
        Some(&"nvidia") => HardwareDecode::Nvidia,
        Some(&"windows") => HardwareDecode::Windows,
        _ => HardwareDecode::Off,
    }
}

/// Preferences ▸ Import ▸ Hardware Accelerated Decoding: on is Automatic (NVIDIA NVDEC for
/// H.264 / HEVC / AV1 / VP9, then Windows Media Foundation for H.264 / HEVC), off is software only.
pub fn set_hardware_decode(on: bool) {
    set_hardware_decoder(if on { HardwareDecode::Auto } else { HardwareDecode::Off });
}

/// Hollistic: whether Media Foundation decodes H.264 on this machine's GPU.
pub fn windows_decode_available() -> bool {
    #[cfg(windows)]
    {
        mfdec::available()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Hollistic: hardware decode sessions held now (NVDEC and Media Foundation).
pub fn hardware_sessions() -> usize {
    #[cfg(windows)]
    {
        nvdec::sessions() + mfdec::sessions()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Whether this machine has an NVIDIA hardware decoder.
pub fn hardware_decode_available() -> bool {
    #[cfg(windows)]
    {
        effectcraft_nvcodec::decoder_available().is_ok()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Frames decoded on the GPU (NVDEC, and Media Foundation: Hollistic) so far in this
/// process.
pub fn hardware_frames() -> u64 {
    #[cfg(windows)]
    {
        nvdec::frames() + mfdec::frames()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(test)]
mod read_tests {
    /// A folder (and on Unix a device) named as footage is an error, not an endless read.
    #[test]
    fn only_regular_files_are_read_whole() {
        let dir = std::env::temp_dir();
        assert!(super::read_regular_file(&dir).is_err());
        assert!(crate::probe::probe(&dir).is_err(), "probing a folder fails instead of reading it");
        #[cfg(unix)]
        assert!(super::read_regular_file(std::path::Path::new("/dev/zero")).is_err());
        let f = dir.join(format!("ec-read-regular-{}.bin", std::process::id()));
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(super::read_regular_file(&f).unwrap(), b"abc");
        let _ = std::fs::remove_file(f);
    }

    /// An import's error is plain: no nested "decode error: decode error: ..." wrappers.
    #[test]
    fn import_errors_read_plainly() {
        use super::MediaError as E;
        let e = E::Decode("decode error: container: no moov box found".into());
        assert_eq!(e.import_message(), "the file is damaged or incomplete (container: no moov box found)");
        assert_eq!(E::Unsupported("codec xyz".into()).import_message(), "Hollistic can't open this kind of file (codec xyz)");
        assert_eq!(E::Io("the file wasn't found".into()).import_message(), "the file wasn't found");
    }
}
