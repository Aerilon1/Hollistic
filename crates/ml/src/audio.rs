//! Audio input for the speech models: WAV decoding, mixing to mono, resampling and spans.
//!
//! Callers pass files by path (`effectcraft_ml_protocol::AudioRef`): the editor writes WAV
//! everywhere (caption audio, Speech Studio takes, voice references converted on import), so
//! WAV is the one container read here: PCM 8/16/24/32-bit, IEEE float 32/64, plain or
//! `WAVE_FORMAT_EXTENSIBLE`, any rate and channel count. Other formats are refused with a
//! message saying so.
//!
//! [`load`] is the entry point: a file (or a part of it) as 16 kHz mono `f32`, the rate every
//! speech model here reads. Integer PCM maps to `[-1, 1)` as `sample / 2^(bits-1)` (the same
//! as soundfile / torchaudio, so parity data computed in Python matches bit for bit).
//! [`resample`] is a band-limited (Kaiser-windowed sinc) resampler with exact rational phase.

use std::path::Path;

// The resampler lives in `effectcraft-resample` (shared with the host side).
pub use effectcraft_resample::resample;

/// The rate the speech models read.
pub const RATE: u32 = 16_000;

/// Decoded audio: interleaved samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Audio {
    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    /// The channels averaged.
    pub fn mono(&self) -> Vec<f32> {
        let ch = usize::from(self.channels.max(1));
        if ch == 1 {
            return self.samples.clone();
        }
        self.samples.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
    }
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Encoding {
    Int,
    Float,
}

/// Decode a RIFF WAVE file.
pub fn decode_wav(b: &[u8]) -> Result<Audio, String> {
    if b.get(0..4) != Some(b"RIFF") || b.get(8..12) != Some(b"WAVE") {
        let what = if b.get(0..4) == Some(b"RF64") { "RF64 WAV" } else { "not a WAV file" };
        return Err(format!("{what}: only RIFF WAVE audio can be read (convert it to WAV first)"));
    }
    let mut fmt: Option<(Encoding, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    let mut i = 12usize;
    while let (Some(id), Some(len)) = (b.get(i..i + 4), u32_at(b, i + 4)) {
        let start = i + 8;
        let len = usize::try_from(len).unwrap_or(usize::MAX);
        // A truncated last chunk (or an "unknown size" data chunk) runs to the end of the file.
        let end = start.saturating_add(len).min(b.len());
        let body = b.get(start..end).unwrap_or_default();
        match id {
            b"fmt " => {
                let tag = u16_at(body, 0).ok_or("WAV: short fmt chunk")?;
                let channels = u16_at(body, 2).ok_or("WAV: short fmt chunk")?;
                let rate = u32_at(body, 4).ok_or("WAV: short fmt chunk")?;
                let bits = u16_at(body, 14).ok_or("WAV: short fmt chunk")?;
                // WAVE_FORMAT_EXTENSIBLE: the real format is the sub-format GUID's first word.
                let tag = if tag == 0xFFFE { u16_at(body, 24).ok_or("WAV: short extensible fmt chunk")? } else { tag };
                let enc = match tag {
                    1 => Encoding::Int,
                    3 => Encoding::Float,
                    t => return Err(format!("WAV: format {t:#06x} is compressed; only PCM and float WAV can be read")),
                };
                fmt = Some((enc, channels, rate, bits));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        if data.is_some() && fmt.is_some() {
            break;
        }
        // Chunks are padded to an even size.
        i = start.saturating_add(len).saturating_add(len & 1);
    }
    let (enc, channels, rate, bits) = fmt.ok_or("WAV: no fmt chunk")?;
    let data = data.ok_or("WAV: no data chunk")?;
    if channels == 0 || rate == 0 {
        return Err(format!("WAV: {channels} channels at {rate} Hz"));
    }
    // Integer PCM of 12, 20, … bits sits left-justified in whole bytes (the
    // padding bits are zero), so it reads as its container width.
    let bits = if enc == Encoding::Int && (1..32).contains(&bits) { bits.div_ceil(8) * 8 } else { bits };
    let samples: Vec<f32> = match (enc, bits) {
        (Encoding::Int, 8) => data.iter().map(|&s| (f32::from(s) - 128.0) / 128.0).collect(),
        (Encoding::Int, 16) => data.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)) / 32_768.0).collect(),
        (Encoding::Int, 24) => data.as_chunks::<3>().0.iter().map(|[a, b, c]| (i32::from_le_bytes([0, *a, *b, *c]) >> 8) as f32 / 8_388_608.0).collect(),
        (Encoding::Int, 32) => data.as_chunks::<4>().0.iter().map(|c| (f64::from(i32::from_le_bytes(*c)) / 2_147_483_648.0) as f32).collect(),
        (Encoding::Float, 32) => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        (Encoding::Float, 64) => data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
        _ => return Err(format!("WAV: {bits}-bit {} samples are not supported", if enc == Encoding::Int { "integer" } else { "float" })),
    };
    let ch = usize::from(channels);
    let mut samples = samples;
    samples.truncate(samples.len() / ch * ch);
    // Non-finite floats would poison every model downstream.
    for s in &mut samples {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    Ok(Audio { rate, channels, samples })
}

/// Read and decode a WAV file.
pub fn read_wav(path: &Path) -> Result<Audio, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_wav(&b).map_err(|e| format!("{}: {e}", path.display()))
}

/// Sample index of `seconds` at `rate` (rounded, clamped to `0..=len`).
pub fn sample_at(seconds: f64, rate: u32, len: usize) -> usize {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    let i = (seconds * f64::from(rate)).round();
    if i >= len as f64 { len } else { i as usize }
}

/// The part `[start, end)` (seconds; `None` = the start / the end) of mono samples at `rate`.
pub fn span(x: &[f32], rate: u32, start: Option<f64>, end: Option<f64>) -> Result<&[f32], String> {
    if let (Some(s), Some(e)) = (start, end)
        && e < s
    {
        return Err(format!("the span ends ({e} s) before it starts ({s} s)"));
    }
    let a = start.map_or(0, |s| sample_at(s, rate, x.len()));
    let b = end.map_or(x.len(), |e| sample_at(e, rate, x.len()));
    x.get(a..b.max(a)).ok_or_else(|| "bad span".to_string())
}

/// `path` (or its part `[start, end)` in seconds) as 16 kHz mono.
pub fn load(path: &Path, start: Option<f64>, end: Option<f64>) -> Result<Vec<f32>, String> {
    let audio = read_wav(path)?;
    to_16k_span(&audio.mono(), audio.rate, start, end).map_err(|e| format!("{}: {e}", path.display()))
}

/// Mono `x` at `rate` → its part `[start, end)` (seconds) at 16 kHz. The result is the same
/// as resampling the whole signal and cutting it on the 16 kHz grid (`round(t · 16000)`), but
/// only the part (plus the filter's reach) is resampled.
pub fn to_16k_span(x: &[f32], rate: u32, start: Option<f64>, end: Option<f64>) -> Result<Vec<f32>, String> {
    if rate == RATE || rate == 0 {
        return span(x, RATE, start, end).map(<[f32]>::to_vec);
    }
    if let (Some(s), Some(e)) = (start, end)
        && e < s
    {
        return Err(format!("the span ends ({e} s) before it starts ({s} s)"));
    }
    let (up, down) = effectcraft_resample::ratio(rate, RATE);
    let total = (x.len() as u64 * up).div_ceil(down) as usize;
    let a = start.map_or(0, |s| sample_at(s, RATE, total));
    let b = end.map_or(total, |e| sample_at(e, RATE, total)).max(a);
    // Input range with the filter's reach, its start on a multiple of `down` so output sample 0
    // of the piece is output sample `lo / down · up` of the whole.
    let reach = effectcraft_resample::reach(rate, RATE) as u64 + 1;
    let in_a = (a as u64 * down) / up;
    let in_b = (b as u64 * down).div_ceil(up);
    let lo = in_a.saturating_sub(reach) / down * down;
    let hi = (in_b + reach).min(x.len() as u64);
    let piece = x.get(lo as usize..hi as usize).unwrap_or_default();
    let y = resample(piece, rate, RATE);
    let j0 = (lo / down * up) as usize;
    let (from, to) = (a.saturating_sub(j0), b.saturating_sub(j0));
    let mut out = y.get(from.min(y.len())..to.min(y.len())).unwrap_or_default().to_vec();
    // Past the end of the piece the signal is zero, exactly as for the whole file.
    out.resize(b - a, 0.0);
    Ok(out)
}

/// Mono `x` at `rate` as a WAV file (IEEE float 32-bit; the folder is created, an
/// existing file replaced through a temporary file next to it).
pub fn write_wav_f32(path: &Path, x: &[f32], rate: u32) -> Result<(), String> {
    write_wav_f32_channels(path, x, rate, 1)
}

/// [`write_wav_f32`] of interleaved `x` with `channels` channels.
pub fn write_wav_f32_channels(path: &Path, x: &[f32], rate: u32, channels: u16) -> Result<(), String> {
    let channels = channels.max(1);
    let data_len = u32::try_from(x.len().saturating_mul(4)).map_err(|_| format!("{}: too long for a WAV file", path.display()))?;
    let mut b = Vec::with_capacity(x.len() * 4 + 58);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(50u32.saturating_add(data_len)).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&18u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&rate.saturating_mul(4 * u32::from(channels)).to_le_bytes());
    b.extend_from_slice(&(4 * channels).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    // Non-PCM formats carry a `fact` chunk (frame count).
    b.extend_from_slice(b"fact");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&u32::try_from(x.len() / usize::from(channels)).unwrap_or(u32::MAX).to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".part");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, &b).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

// DeepFilterNet3's signal path and the `separate` command (Voice Isolation).
pub mod dfn;
pub mod separate;
// Best: the separation model's STFT / branch sum, its segments, the `htdemucs` request.
pub mod chunks;
pub mod demucs;
pub mod separate_best;
// ClearVoice (denoise / restore) around its ONNX exports: the front ends, windows, band substitution.
pub mod clearvoice;
// Sidon around its ONNX exports: the input stage, the w2v-BERT features, the chunks.
pub mod sidon;
// The worker's `enhance` command over both.
pub mod enhance;

#[cfg(test)]
mod tests;
