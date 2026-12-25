//! The frame, signature, barcode and audio metrics of the regression suite.
//!
//! Frames are 8-bit RGBA (`image::RgbaImage`); every metric reads the RGB channels. Thresholds
//! default to the CPU tier ([`Thresholds::cpu`]): PSNR ≥ 45 dB, SSIM ≥ 0.995, at most
//! 0.1 % of pixels changed by more than 8/255, quarter-resolution mean difference ≤ 1.0.
//! Bit-exactness is reported, never required. An earlier version added the STFT spectral distance
//! ([`spectral_distance`]), the alpha and luma-code checks of the export matrix; LPIPS comes later
//! (the Flow Retime plan).

use std::path::Path;

use image::RgbaImage;

use crate::media::FrameId;

// ---------------------------------------------------------------- frames

/// How two frames of the same size compare.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameMetrics {
    pub exact: bool,
    /// dB over RGB; infinite when the frames are equal.
    pub psnr: f64,
    pub ssim: f64,
    /// Fraction (0..1) of pixels with any channel more than 8/255 apart.
    pub changed: f64,
    /// Mean absolute difference (0–255) of the 4×-downsampled frames.
    pub quarter: f64,
    /// The largest channel difference, in sample units (0–255 over RGB for 8-bit
    /// frames; 0–65535 over RGBA for 16-bit ones).
    pub max_diff: f64,
}

fn same_size(a: &RgbaImage, b: &RgbaImage) -> Result<(), String> {
    if a.dimensions() == b.dimensions() { Ok(()) } else { Err(format!("size {}×{} vs {}×{}", b.width(), b.height(), a.width(), a.height())) }
}

/// PSNR (dB) over the RGB channels of two same-size 8-bit frames; infinite when equal.
pub fn psnr(a: &RgbaImage, b: &RgbaImage) -> Result<f64, String> {
    same_size(a, b)?;
    let (mut se, mut n) = (0f64, 0u64);
    for (p, q) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            let d = p[c] as f64 - q[c] as f64;
            se += d * d;
            n += 1;
        }
    }
    let mse = se / n.max(1) as f64;
    Ok(if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() })
}

fn luma_plane(img: &RgbaImage) -> Vec<f64> {
    img.pixels().map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64).collect()
}

/// Mean SSIM of the luma over 8×8 windows (stride 4), the standard constants for 8-bit data.
/// Frames smaller than a window are compared as one window.
pub fn ssim(a: &RgbaImage, b: &RgbaImage) -> Result<f64, String> {
    same_size(a, b)?;
    let (w, h) = (a.width() as usize, a.height() as usize);
    let (la, lb) = (luma_plane(a), luma_plane(b));
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let win = 8usize.min(w).min(h).max(1);
    let window = |x0: usize, y0: usize| -> f64 {
        let n = (win * win) as f64;
        let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for y in y0..y0 + win {
            for x in x0..x0 + win {
                let i = y * w + x;
                let (p, q) = (la.get(i).copied().unwrap_or(0.0), lb.get(i).copied().unwrap_or(0.0));
                sa += p;
                sb += q;
                saa += p * p;
                sbb += q * q;
                sab += p * q;
            }
        }
        let (ma, mb) = (sa / n, sb / n);
        let (va, vb, cov) = (saa / n - ma * ma, sbb / n - mb * mb, sab / n - ma * mb);
        ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    };
    let (mut sum, mut count) = (0f64, 0usize);
    let mut y = 0;
    while y + win <= h {
        let mut x = 0;
        while x + win <= w {
            sum += window(x, y);
            count += 1;
            x += 4;
        }
        y += 4;
    }
    Ok(if count == 0 { 1.0 } else { sum / count as f64 })
}

/// Fraction of pixels whose RGB differ by more than `tol` (0–255) in any channel.
pub fn changed_fraction(a: &RgbaImage, b: &RgbaImage, tol: u8) -> Result<f64, String> {
    same_size(a, b)?;
    let n = a.pixels().zip(b.pixels()).filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > tol)).count();
    Ok(n as f64 / (a.width() as u64 * a.height() as u64).max(1) as f64)
}

/// Box-downsample by 4 (a partial last block averages what it has).
fn quarter(img: &RgbaImage) -> (usize, usize, Vec<[f64; 3]>) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (qw, qh) = (w.div_ceil(4), h.div_ceil(4));
    let mut out = vec![[0f64; 3]; qw * qh];
    let mut n = vec![0u32; qw * qh];
    for (x, y, p) in img.enumerate_pixels() {
        let i = (y as usize / 4) * qw + x as usize / 4;
        if let (Some(o), Some(k)) = (out.get_mut(i), n.get_mut(i)) {
            for c in 0..3 {
                o[c] += p[c] as f64;
            }
            *k += 1;
        }
    }
    for (o, k) in out.iter_mut().zip(&n) {
        for v in o.iter_mut() {
            *v /= (*k).max(1) as f64;
        }
    }
    (qw, qh, out)
}

/// Mean absolute difference (0–255) of the quarter-resolution frames: forgives sub-pixel shifts,
/// catches visible drift.
pub fn quarter_mean_diff(a: &RgbaImage, b: &RgbaImage) -> Result<f64, String> {
    same_size(a, b)?;
    let ((_, _, qa), (_, _, qb)) = (quarter(a), quarter(b));
    let s: f64 = qa.iter().zip(&qb).map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f64>()).sum();
    Ok(s / (qa.len() * 3).max(1) as f64)
}

/// All frame metrics of `new` against `reference`.
pub fn frame_metrics(reference: &RgbaImage, new: &RgbaImage) -> Result<FrameMetrics, String> {
    same_size(reference, new)?;
    let exact = reference.as_raw() == new.as_raw();
    Ok(FrameMetrics {
        exact,
        psnr: psnr(reference, new)?,
        ssim: if exact { 1.0 } else { ssim(reference, new)? },
        changed: changed_fraction(reference, new, 8)?,
        quarter: quarter_mean_diff(reference, new)?,
        max_diff: reference.pixels().zip(new.pixels()).flat_map(|(p, q)| (0..3).map(move |c| p[c].abs_diff(q[c]) as f64)).fold(0.0, f64::max),
    })
}

/// A 16-bit RGBA frame (`png16` checkpoints).
pub type Image16 = image::ImageBuffer<image::Rgba<u16>, Vec<u16>>;

/// A 16-bit frame rounded to 8 bits (what `ssim` and `quarter` read).
pub fn to_rgba8(img: &Image16) -> RgbaImage {
    image::DynamicImage::ImageRgba16(img.clone()).to_rgba8()
}

/// All frame metrics of two 16-bit frames, per channel at 16 bits with alpha included: PSNR over
/// R, G, B and A (peak 65535, so the dB thresholds mean the same as for 8-bit frames), the
/// fraction of pixels with any channel more than 8/255 (2056 of 65535) apart, the largest channel
/// difference in 16-bit units, and SSIM and the quarter-resolution difference on the 8-bit
/// rounding (they are coarse measures; their thresholds are in 8-bit units).
pub fn frame_metrics16(reference: &Image16, new: &Image16) -> Result<FrameMetrics, String> {
    if reference.dimensions() != new.dimensions() {
        return Err(format!("size {}×{} vs {}×{}", new.width(), new.height(), reference.width(), reference.height()));
    }
    let exact = reference.as_raw() == new.as_raw();
    let (mut se, mut n, mut max_diff, mut changed) = (0f64, 0u64, 0u32, 0u64);
    for (p, q) in reference.pixels().zip(new.pixels()) {
        let mut any = false;
        for c in 0..4 {
            let d = u32::from(p[c].abs_diff(q[c]));
            se += f64::from(d) * f64::from(d);
            n += 1;
            max_diff = max_diff.max(d);
            any |= d > 8 * 257;
        }
        changed += u64::from(any);
    }
    let mse = se / n.max(1) as f64;
    let (r8, n8) = (to_rgba8(reference), to_rgba8(new));
    Ok(FrameMetrics {
        exact,
        psnr: if mse == 0.0 { f64::INFINITY } else { 10.0 * (65535.0 * 65535.0 / mse).log10() },
        ssim: if exact { 1.0 } else { ssim(&r8, &n8)? },
        changed: changed as f64 / (u64::from(reference.width()) * u64::from(reference.height())).max(1) as f64,
        quarter: quarter_mean_diff(&r8, &n8)?,
        max_diff: f64::from(max_diff),
    })
}

/// Pass thresholds of a frame comparison (a workflow checkpoint can override each).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    pub psnr: f64,
    pub ssim: f64,
    pub changed: f64,
    pub quarter: f64,
    /// Largest signature cell difference (0–255) between a frame and its reference.
    pub signature: f64,
    /// Largest RMS difference (dB) of a 50 ms audio window.
    pub rms_db: f64,
    /// Largest channel difference in sample units of the checkpoint's format
    /// (8-bit for `png8`, 16-bit for `png16`); `None` (the default) doesn't check it.
    pub max_diff: Option<f64>,
}

impl Thresholds {
    /// Decision R2, CPU tier.
    pub fn cpu() -> Thresholds {
        Thresholds { psnr: 45.0, ssim: 0.995, changed: 0.001, quarter: 1.0, signature: 2.0, rms_db: 0.5, max_diff: None }
    }

    /// Decision R2, GPU tier: PSNR ≥ 35 dB, SSIM ≥ 0.98, at most 1 % of pixels
    /// more than 8/255 apart, quarter-resolution mean ≤ 3. R2 names no signature limit for the
    /// GPU: 3 levels (the CPU's 2 plus one for the GPU compositor's rounding).
    pub fn gpu() -> Thresholds {
        Thresholds { psnr: 35.0, ssim: 0.98, changed: 0.01, quarter: 3.0, signature: 3.0, rms_db: 0.5, max_diff: None }
    }

    /// The defaults of a tier (`gpu`, else the CPU's).
    pub fn for_tier(tier: &str) -> Thresholds {
        if tier == "gpu" { Thresholds::gpu() } else { Thresholds::cpu() }
    }

    /// `self` with the fields of a JSON object (`{"psnr": 40, …}`) replaced.
    pub fn with(mut self, v: Option<&serde_json::Value>) -> Result<Thresholds, String> {
        let Some(o) = v.and_then(serde_json::Value::as_object) else {
            return match v {
                None | Some(serde_json::Value::Null) => Ok(self),
                Some(other) => Err(format!("thresholds: an object, not {other}")),
            };
        };
        for (k, x) in o {
            let x = x.as_f64().ok_or_else(|| format!("thresholds.{k}: a number"))?;
            match k.as_str() {
                "psnr" => self.psnr = x,
                "ssim" => self.ssim = x,
                "changed" => self.changed = x,
                "quarter" => self.quarter = x,
                "signature" => self.signature = x,
                "rmsDb" => self.rms_db = x,
                "maxDiff" => self.max_diff = Some(x),
                other => return Err(format!("thresholds: unknown `{other}` (psnr, ssim, changed, quarter, signature, rmsDb, maxDiff)")),
            }
        }
        Ok(self)
    }

    /// The thresholds `m` misses, described (`PSNR 41.2 (>= 45)`); empty when it passes.
    pub fn misses(&self, m: &FrameMetrics) -> Vec<String> {
        let mut out = vec![];
        if m.psnr < self.psnr {
            out.push(format!("PSNR {:.1} (>= {})", m.psnr, self.psnr));
        }
        if m.ssim < self.ssim {
            out.push(format!("SSIM {:.4} (>= {})", m.ssim, self.ssim));
        }
        if m.changed > self.changed {
            out.push(format!("changed {:.3} % (<= {} %)", m.changed * 100.0, self.changed * 100.0));
        }
        if m.quarter > self.quarter {
            out.push(format!("quarter-res diff {:.2} (<= {})", m.quarter, self.quarter));
        }
        if let Some(limit) = self.max_diff
            && m.max_diff > limit
        {
            out.push(format!("max channel diff {} (<= {limit})", m.max_diff));
        }
        out
    }
}

// ---------------------------------------------------------------- signatures

/// Grid of a frame signature.
pub const SIG_COLS: usize = 16;
pub const SIG_ROWS: usize = 9;

/// A frame's 16×9 grid of RGB means (0–255), row by row.
pub type Signature = Vec<[f32; 3]>;

/// The signature of a frame.
pub fn signature(img: &RgbaImage) -> Signature {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut sum = vec![[0f64; 3]; SIG_COLS * SIG_ROWS];
    let mut n = vec![0u32; SIG_COLS * SIG_ROWS];
    for (x, y, p) in img.enumerate_pixels() {
        let (cx, cy) = (x as usize * SIG_COLS / w.max(1), y as usize * SIG_ROWS / h.max(1));
        let i = cy.min(SIG_ROWS - 1) * SIG_COLS + cx.min(SIG_COLS - 1);
        if let (Some(s), Some(k)) = (sum.get_mut(i), n.get_mut(i)) {
            for c in 0..3 {
                s[c] += p[c] as f64;
            }
            *k += 1;
        }
    }
    sum.iter().zip(&n).map(|(s, k)| s.map(|v| (v / (*k).max(1) as f64) as f32)).collect()
}

/// The largest cell difference (0–255) of two signatures (infinite when their grids differ).
pub fn signature_diff(a: &Signature, b: &Signature) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter().zip(b).flat_map(|(p, q)| (0..3).map(move |c| (p[c] - q[c]).abs() as f64)).fold(0.0, f64::max)
}

/// How a sequence of signatures compares with its reference.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqReport {
    pub ref_len: usize,
    pub new_len: usize,
    /// The frame (index in the sequence) with the largest difference, and that difference.
    pub worst: Option<(usize, f64)>,
    /// What's wrong, if anything: the first frame over `tol`, with a diagnosis (a duplicated or
    /// a dropped frame) when the neighbours explain it.
    pub problem: Option<String>,
}

/// Compare signatures of every output frame with the reference's: catches dropped, duplicated
/// and reordered frames that sampled frames would miss.
pub fn compare_signatures(reference: &[Signature], new: &[Signature], tol: f64) -> SeqReport {
    let mut worst: Option<(usize, f64)> = None;
    let mut first_bad = None;
    for (i, (r, n)) in reference.iter().zip(new).enumerate() {
        let d = signature_diff(r, n);
        if worst.is_none_or(|(_, w)| d > w) {
            worst = Some((i, d));
        }
        if d > tol && first_bad.is_none() {
            first_bad = Some(i);
        }
    }
    let near = |a: Option<&Signature>, b: Option<&Signature>| matches!((a, b), (Some(a), Some(b)) if signature_diff(a, b) <= tol);
    let problem = match first_bad {
        Some(i) => {
            let d = worst.map_or(0.0, |(_, w)| w);
            let why = if i > 0 && near(new.get(i), new.get(i - 1)) && !near(reference.get(i), reference.get(i - 1)) {
                format!("frame {i} repeats frame {} (a duplicated frame)", i - 1)
            } else if near(new.get(i), reference.get(i + 1)) {
                format!("frame {i} shows reference frame {} (a dropped frame)", i + 1)
            } else if i > 0 && near(new.get(i), reference.get(i - 1)) {
                format!("frame {i} shows reference frame {} (a duplicated or inserted frame)", i - 1)
            } else {
                format!("frame {i} differs (signature cell diff up to {d:.1} > {tol})")
            };
            Some(if reference.len() != new.len() { format!("{why}; {} frames vs {} in the reference", new.len(), reference.len()) } else { why })
        }
        None if reference.len() != new.len() => Some(format!("{} frames vs {} in the reference", new.len(), reference.len())),
        None => None,
    };
    SeqReport { ref_len: reference.len(), new_len: new.len(), worst, problem }
}

/// The first place a decoded barcode sequence departs from the expected one.
pub fn barcode_mismatch(got: &[Option<FrameId>], expect: &[Option<FrameId>]) -> Option<String> {
    let show = |v: &Option<FrameId>| v.map_or("no barcode".to_string(), |f| format!("({}, {})", f.frame, f.tag));
    for (i, (g, e)) in got.iter().zip(expect).enumerate() {
        if g != e {
            return Some(format!("frame {i}: expected {}, got {}", show(e), show(g)));
        }
    }
    (got.len() != expect.len()).then(|| format!("{} frames, expected {}", got.len(), expect.len()))
}

// ---------------------------------------------------------------- audio

/// Interleaved samples (-1..1).
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// Write a 16-bit PCM WAV.
pub fn write_wav(path: &Path, a: &Audio) -> Result<(), String> {
    let data_len = (a.samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data_len as usize);
    let ch = a.channels.max(1);
    b.extend(b"RIFF");
    b.extend((36 + data_len).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(ch.to_le_bytes());
    b.extend(a.rate.to_le_bytes());
    b.extend((a.rate * u32::from(ch) * 2).to_le_bytes());
    b.extend((ch * 2).to_le_bytes());
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend(data_len.to_le_bytes());
    for s in &a.samples {
        b.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(i)?, *b.get(i + 1)?]))
}
fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*b.get(i)?, *b.get(i + 1)?, *b.get(i + 2)?, *b.get(i + 3)?]))
}

/// Read a PCM (16 / 24 / 32-bit) or float (32-bit) WAV.
pub fn read_wav(path: &Path) -> Result<Audio, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_wav(&b).ok_or_else(|| format!("{}: not a PCM or float WAV", path.display()))
}

fn parse_wav(b: &[u8]) -> Option<Audio> {
    if b.get(..4)? != b"RIFF" || b.get(8..12)? != b"WAVE" {
        return None;
    }
    let (mut fmt, mut i) = (None, 12usize);
    while i + 8 <= b.len() {
        let (id, len) = (b.get(i..i + 4)?, u32_at(b, i + 4)? as usize);
        let body = i + 8;
        if id == b"fmt " {
            let tag = u16_at(b, body)?;
            let tag = if tag == 0xFFFE { u16_at(b, body + 24)? } else { tag };
            fmt = Some((tag, u16_at(b, body + 2)?, u32_at(b, body + 4)?, u16_at(b, body + 14)?));
        } else if id == b"data" {
            let (tag, ch, rate, bits) = fmt?;
            let data = b.get(body..(body + len).min(b.len()))?;
            let samples: Vec<f32> = match (tag, bits) {
                (1, 16) => data.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect(),
                (1, 24) => data.as_chunks::<3>().0.iter().map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0).collect(),
                (1, 32) => data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f32 / 2_147_483_648.0).collect(),
                (3, 32) => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                _ => return None,
            };
            return Some(Audio { rate, channels: ch.max(1), samples });
        }
        i = body + len + (len & 1);
    }
    None
}

/// The mean of the channels.
pub fn mono(a: &Audio) -> Vec<f32> {
    let ch = usize::from(a.channels.max(1));
    a.samples.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
}

/// RMS (dBFS, floor −120) of each `window_s` window.
pub fn rms_db_windows(x: &[f32], rate: u32, window_s: f64) -> Vec<f64> {
    let n = ((rate as f64 * window_s).round() as usize).max(1);
    x.chunks(n)
        .map(|w| {
            let ms = w.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / w.len().max(1) as f64;
            if ms <= 1e-12 { -120.0 } else { (10.0 * ms.log10()).max(-120.0) }
        })
        .collect()
}

/// Power of `freq` in `x` (Goertzel, Hann-windowed), normalised so a full-scale sine is ~0.25.
pub fn goertzel(x: &[f32], rate: u32, freq: f64) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let w = std::f64::consts::TAU * freq / rate as f64;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0f64, 0f64);
    for (i, v) in x.iter().enumerate() {
        let hann = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
        let s = *v as f64 * hann + coeff * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    let p = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    // A Hann window keeps half the amplitude.
    p / ((n as f64 / 2.0) * (n as f64 / 2.0))
}

/// Which of `freqs` sounds in each `window_s` window: the index of the strongest, when it's
/// audible (above −60 dBFS) and at least 4× stronger than the runner-up; `None` otherwise
/// (silence, a mix at a cut, noise).
pub fn tone_ids(x: &[f32], rate: u32, freqs: &[f64], window_s: f64) -> Vec<Option<usize>> {
    let n = ((rate as f64 * window_s).round() as usize).max(1);
    x.chunks(n)
        .map(|w| {
            let rms = (w.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / w.len().max(1) as f64).sqrt();
            if w.len() < n / 2 || rms < 1e-3 {
                return None;
            }
            let mut p: Vec<(usize, f64)> = freqs.iter().enumerate().map(|(i, f)| (i, goertzel(w, rate, *f))).collect();
            p.sort_by(|a, b| b.1.total_cmp(&a.1));
            match (p.first(), p.get(1)) {
                (Some(a), Some(b)) if a.1 > 4.0 * b.1 => Some(a.0),
                (Some(a), None) if a.1 > 1e-6 => Some(a.0),
                _ => None,
            }
        })
        .collect()
}

/// The largest sample-to-sample step in `x[from..to]` (clicks at cuts).
pub fn max_step(x: &[f32], from: usize, to: usize) -> f32 {
    let to = to.min(x.len());
    let from = from.min(to);
    x.get(from..to).map_or(0.0, |s| s.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max))
}

/// The first 50 ms window whose RMS moved more than `tol_db` (windows quieter than −60 dBFS in
/// both are skipped), or a length mismatch.
pub fn rms_mismatch(reference: &[f64], new: &[f64], tol_db: f64) -> Option<String> {
    for (i, (r, n)) in reference.iter().zip(new).enumerate() {
        if (*r > -60.0 || *n > -60.0) && (r - n).abs() > tol_db {
            return Some(format!("window {i} ({:.2} s): RMS {n:.2} dB vs {r:.2} dB (±{tol_db})", i as f64 * 0.05));
        }
    }
    (reference.len() != new.len()).then(|| format!("{} RMS windows vs {} in the reference", new.len(), reference.len()))
}

// ---------------------------------------------------------------- export checks

/// The STFT of [`spectral_distance`]: 1024-point Hann window, hop 256.
pub const STFT_SIZE: usize = 1024;
pub const STFT_HOP: usize = 256;
/// The band the spectral distance reads (Hz).
pub const STFT_BAND: (f64, f64) = (50.0, 16_000.0);
/// Magnitudes below this (full scale = 1, so -80 dBFS) count as silence: two bins that are both
/// below it are the same bin, whatever the codec's noise floor does down there.
const STFT_FLOOR: f64 = 1e-4;

/// The STFT spectral distance of two mono signals (dB): both are cut into
/// 1024-sample Hann-windowed frames every 256 samples (the shorter one sets the length), each
/// frame's magnitudes are scaled so a full-scale sine reads 1, floored at -80 dBFS and taken in
/// dB, and the result is the root mean square of the difference over the bins from 50 Hz to
/// 16 kHz and all frames. 0 for identical signals; a lossy codec that keeps the spectrum keeps it
/// small, a missing band or added noise raises it.
pub fn spectral_distance(a: &[f32], b: &[f32], rate: u32) -> Result<f64, String> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    let n = a.len().min(b.len());
    if rate == 0 || n < STFT_SIZE {
        return Err(format!("{n} samples at {rate} Hz are fewer than one {STFT_SIZE}-sample window"));
    }
    let lo = ((STFT_BAND.0 * STFT_SIZE as f64 / f64::from(rate)).ceil() as usize).max(1);
    let hi = ((STFT_BAND.1 * STFT_SIZE as f64 / f64::from(rate)).floor() as usize).min(STFT_SIZE / 2);
    if lo > hi {
        return Err(format!("a {rate} Hz signal has no bins between {} and {} Hz", STFT_BAND.0, STFT_BAND.1));
    }
    let window: Vec<f32> = (0..STFT_SIZE).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / STFT_SIZE as f64).cos()) as f32).collect();
    let scale = 2.0 / window.iter().map(|w| f64::from(*w)).sum::<f64>();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(STFT_SIZE);
    let frame = |x: &[f32], start: usize, buf: &mut [Complex<f32>]| {
        for (i, (c, w)) in buf.iter_mut().zip(&window).enumerate() {
            *c = Complex::new(x.get(start + i).copied().unwrap_or(0.0) * w, 0.0);
        }
        fft.process(buf);
    };
    let level = |c: &Complex<f32>| 20.0 * (f64::from(c.norm()) * scale).max(STFT_FLOOR).log10();
    let (mut ba, mut bb) = (vec![Complex::new(0.0f32, 0.0); STFT_SIZE], vec![Complex::new(0.0f32, 0.0); STFT_SIZE]);
    let (mut sum, mut count, mut start) = (0.0f64, 0u64, 0usize);
    while start + STFT_SIZE <= n {
        frame(a, start, &mut ba);
        frame(b, start, &mut bb);
        for k in lo..=hi {
            if let (Some(x), Some(y)) = (ba.get(k), bb.get(k)) {
                let d = level(x) - level(y);
                sum += d * d;
                count += 1;
            }
        }
        start += STFT_HOP;
    }
    Ok((sum / count.max(1) as f64).sqrt())
}

/// The alpha of an exported-and-imported frame against the plate's: inside `band`
/// (`x, y, w, h`) it equals the plate's within `tol` (of 255), everywhere else it is opaque
/// (within `tol`). `None` when it does; otherwise the first pixel that doesn't. A plate with no
/// transparent pixel in the band is itself an error (the check would prove nothing).
pub fn alpha_mismatch(plate: &RgbaImage, got: &RgbaImage, band: (u32, u32, u32, u32), tol: u8) -> Option<String> {
    if let Err(e) = same_size(plate, got) {
        return Some(e);
    }
    let inside = |x: u32, y: u32| x >= band.0 && x < band.0.saturating_add(band.2) && y >= band.1 && y < band.1.saturating_add(band.3);
    let mut transparent = 0u64;
    for (x, y, p) in plate.enumerate_pixels() {
        let Some(g) = got.get_pixel_checked(x, y).map(|g| g[3]) else { continue };
        if inside(x, y) {
            transparent += u64::from(p[3] < 255 - tol);
            if p[3].abs_diff(g) > tol {
                return Some(format!("band pixel {x},{y}: alpha {g}, the plate's is {} (±{tol})", p[3]));
            }
        } else if 255 - g > tol {
            return Some(format!("pixel {x},{y} outside the band: alpha {g}, expected opaque (±{tol})"));
        }
    }
    (transparent == 0).then(|| "the plate has no transparent pixel in the band: nothing to check".to_string())
}

/// How much of the 8-bit staircase a decoded grey ramp carries: `rect`
/// (`x, y, w, h`) of `got` against the same pixels of `plate` (the fine ramp, rendered at the
/// project's depth). Per column, the mean straight BT.709 luma over the rect's rows; then the
/// share `β` of the 8-bit rounding error `round(p · 255) / 255 − p` that the decoded column's
/// error `g − p` carries (least squares, both with their means removed, so a level offset doesn't
/// count). About 1: the ramp went through 8 bits (a lossy codec smooths the steps a little, so
/// less); about 0: more than 8 bits survived. Counting distinct codes can't tell: a lossy codec's
/// noise spreads an 8-bit ramp over hundreds of 10-bit codes. Columns at the ends (luma within
/// 1 % of 0 or 1, where video levels clip) are left out. `None` without at least 16 usable
/// columns or when the ramp is too shallow for 8 bits to show steps. (HEVC Main10.)
/// Ported from the earlier review WIP (`8e78a403`).
pub fn eight_bit_share(plate: &effectcraft_raster::Image, got: &effectcraft_raster::Image, rect: (u32, u32, u32, u32)) -> Option<f64> {
    let (x0, y0, w, h) = rect;
    let luma = |img: &effectcraft_raster::Image, x: u32| -> Option<f64> {
        let (mut sum, mut n) = (0.0f64, 0u32);
        for y in y0..y0.saturating_add(h).min(img.height) {
            let p = img.data.get(y as usize * img.width as usize + x as usize)?;
            if p[3] > 0.0 {
                sum += f64::from((0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / p[3]);
                n += 1;
            }
        }
        (n > 0).then(|| sum / f64::from(n))
    };
    let mut cols = vec![];
    for x in x0..x0.saturating_add(w).min(plate.width.min(got.width)) {
        if let (Some(p), Some(g)) = (luma(plate, x), luma(got, x))
            && (0.01..=0.99).contains(&p)
        {
            cols.push((g - p, (p * 255.0).round() / 255.0 - p));
        }
    }
    if cols.len() < 16 {
        return None;
    }
    let n = cols.len() as f64;
    let (me, md) = (cols.iter().map(|c| c.0).sum::<f64>() / n, cols.iter().map(|c| c.1).sum::<f64>() / n);
    let (mut ed, mut dd) = (0.0, 0.0);
    for (e, d) in &cols {
        ed += (e - me) * (d - md);
        dd += (d - md) * (d - md);
    }
    // 8-bit steps of a real ramp: rounding errors of a few tenths of a code on average.
    (dd / n > (0.1 / 255.0f64).powi(2)).then(|| ed / dd)
}

/// The energy centroid (seconds) of `x`'s second difference between `from_s` and `to_s`: a noise
/// click is broadband, so the second difference (a high-pass that removes the 440 / 660 Hz tones
/// by a factor of a thousand) is all click. A 5 ms click of amplitude 0.6 holds about 170 of energy;
/// the tones alone hold 0.003 per 100 ms, so less than 1 is "no click".
fn click_centroid(x: &[f32], rate: u32, from_s: f64, to_s: f64) -> Option<f64> {
    let (lo, hi) = (((from_s * f64::from(rate)).max(2.0)) as usize, ((to_s * f64::from(rate)) as usize).min(x.len()));
    let (mut sum, mut weighted) = (0.0f64, 0.0f64);
    for n in lo..hi {
        let (a, b, c) = (x.get(n)?, x.get(n - 1)?, x.get(n - 2)?);
        let e = f64::from(a - 2.0 * b + c).powi(2);
        sum += e;
        weighted += e * n as f64;
    }
    (sum > 1.0).then(|| weighted / sum / f64::from(rate))
}

/// How far (ms, later is positive) the click in `got` lies from the click in
/// `reference`: the lag (within ±10 ms, interpolated between samples) that best lines up the two
/// second differences within `half_window_s` of `around_s`. `None` when either has no click there.
///
/// The shift was the difference of the two energy centroids, but a lossy codec's
/// post-echo (Opus) spreads the click's energy after it and moved the centroid by 1.3 ms with the
/// audio itself in sync; the cross-correlation peak stays on the click.
pub fn click_shift_ms(reference: &[f32], got: &[f32], rate: u32, around_s: f64, half_window_s: f64) -> Option<f64> {
    let (from, to) = (around_s - half_window_s, around_s + half_window_s);
    click_centroid(reference, rate, from, to)?;
    click_centroid(got, rate, from, to)?;
    let d2 = |x: &[f32], n: i64| -> f64 {
        let at = |k: i64| usize::try_from(k).ok().and_then(|k| x.get(k)).copied();
        match (at(n), at(n - 1), at(n - 2)) {
            (Some(a), Some(b), Some(c)) => f64::from(a - 2.0 * b + c),
            _ => 0.0,
        }
    };
    let (lo, hi) = ((from * f64::from(rate)).max(2.0) as i64, ((to * f64::from(rate)) as i64).min(reference.len() as i64));
    let r: Vec<f64> = (lo..hi).map(|n| d2(reference, n)).collect();
    let max_lag = i64::from(rate) / 100;
    let corr = |lag: i64| -> f64 { r.iter().zip(lo..).map(|(v, n)| v * d2(got, n + lag)).sum() };
    let c: Vec<f64> = (-max_lag..=max_lag).map(corr).collect();
    let (best, &peak) = c.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    // Parabolic interpolation around the peak.
    let frac = match (best.checked_sub(1).and_then(|i| c.get(i)), c.get(best + 1)) {
        (Some(&l), Some(&h)) => {
            let den = l - 2.0 * peak + h;
            if den < 0.0 { (0.5 * (l - h) / den).clamp(-0.5, 0.5) } else { 0.0 }
        }
        _ => 0.0,
    };
    Some((best as i64 - max_lag) as f64 + frac).map(|lag| lag / f64::from(rate) * 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u32, h: u32, v: u8) -> RgbaImage {
        RgbaImage::from_pixel(w, h, image::Rgba([v, v, v, 255]))
    }

    fn noise(w: u32, h: u32, seed: u32) -> RgbaImage {
        let mut s = seed;
        RgbaImage::from_fn(w, h, |_, _| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let v = (s >> 16) as u8;
            image::Rgba([v, v.wrapping_add(40), v.wrapping_mul(3), 255])
        })
    }

    #[test]
    fn psnr_of_a_known_pair() {
        // Every channel off by 1: MSE 1, PSNR = 20 log10(255) = 48.13 dB.
        let (a, b) = (flat(32, 16, 100), flat(32, 16, 101));
        let p = psnr(&a, &b).unwrap();
        assert!((p - 48.1308).abs() < 1e-3, "{p}");
        // Off by 10 on a quarter of the pixels: MSE 25, PSNR 34.15 dB.
        let mut c = a.clone();
        for (x, y, px) in c.enumerate_pixels_mut() {
            if x < 16 && y < 8 {
                *px = image::Rgba([110, 110, 110, 255]);
            }
        }
        let p = psnr(&a, &c).unwrap();
        assert!((p - 34.1514).abs() < 1e-3, "{p}");
        assert_eq!(psnr(&a, &a).unwrap(), f64::INFINITY);
        assert!(psnr(&a, &flat(8, 8, 0)).is_err());
    }

    #[test]
    fn ssim_is_one_on_identical_images_and_drops_on_noise() {
        let a = noise(64, 36, 7);
        assert!((ssim(&a, &a).unwrap() - 1.0).abs() < 1e-12);
        let b = noise(64, 36, 8);
        assert!(ssim(&a, &b).unwrap() < 0.5);
        let m = frame_metrics(&a, &a).unwrap();
        assert!(m.exact && m.changed == 0.0 && m.quarter == 0.0 && Thresholds::cpu().misses(&m).is_empty());
        let m = frame_metrics(&a, &b).unwrap();
        assert!(!m.exact && Thresholds::cpu().misses(&m).len() == 4, "{m:?}");
    }

    #[test]
    fn changed_pixels_and_quarter_res() {
        let a = flat(40, 40, 50);
        let mut b = a.clone();
        b.put_pixel(3, 3, image::Rgba([59, 50, 50, 255]));
        b.put_pixel(4, 3, image::Rgba([58, 50, 50, 255]));
        assert!((changed_fraction(&a, &b, 8).unwrap() - 1.0 / 1600.0).abs() < 1e-12);
        // One block of 16 pixels with 17 units of difference over 3 channels × 100 blocks.
        assert!((quarter_mean_diff(&a, &b).unwrap() - 17.0 / 16.0 / 300.0).abs() < 1e-9);
    }

    #[test]
    fn goertzel_picks_the_right_tone() {
        let rate = 48_000;
        let tone = |f: f64| -> Vec<f32> { (0..rate as usize / 5).map(|i| (0.3 * (std::f64::consts::TAU * f * i as f64 / rate as f64).sin()) as f32).collect() };
        let freqs = [440.0, 660.0, 880.0];
        for (k, f) in freqs.iter().enumerate() {
            let ids = tone_ids(&tone(*f), rate, &freqs, 0.01);
            assert_eq!(ids.len(), 20);
            assert!(ids.iter().all(|i| *i == Some(k)), "{f} Hz: {ids:?}");
        }
        // Silence and an equal mix aren't any tone.
        assert!(tone_ids(&vec![0.0; 4800], rate, &freqs, 0.01).iter().all(Option::is_none));
        let mix: Vec<f32> = tone(440.0).iter().zip(tone(880.0)).map(|(a, b)| a + b).collect();
        assert!(tone_ids(&mix, rate, &freqs, 0.01).iter().all(Option::is_none));
        // A full-scale-ish sine has the documented power.
        let p = goertzel(&tone(660.0)[..4800], rate, 660.0);
        assert!((p - 0.3 * 0.3 / 4.0).abs() < 0.003, "{p}");
    }

    #[test]
    fn signatures_catch_a_duplicated_and_a_dropped_frame() {
        let frames: Vec<Signature> = (0..10).map(|i| signature(&flat(32, 18, (i * 20) as u8))).collect();
        assert_eq!(frames[0].len(), SIG_COLS * SIG_ROWS);
        let same = compare_signatures(&frames, &frames, 2.0);
        assert_eq!(same.problem, None);
        assert_eq!(same.worst, Some((0, 0.0)));
        // Frame 4 duplicated (and the sequence shifted).
        let mut dup = frames.clone();
        dup.insert(4, frames[3].clone());
        dup.pop();
        let r = compare_signatures(&frames, &dup, 2.0);
        assert!(r.problem.as_deref().is_some_and(|p| p.contains("frame 4 repeats frame 3")), "{r:?}");
        // Frame 6 dropped.
        let mut drop = frames.clone();
        drop.remove(6);
        let r = compare_signatures(&frames, &drop, 2.0);
        let p = r.problem.unwrap_or_default();
        assert!(p.contains("frame 6 shows reference frame 7") && p.contains("9 frames vs 10"), "{p}");
    }

    #[test]
    fn barcode_mismatch_names_the_first_bad_frame() {
        let a = |f, t| Some(FrameId::new(f, t));
        assert_eq!(barcode_mismatch(&[a(0, 0), a(1, 0)], &[a(0, 0), a(1, 0)]), None);
        assert_eq!(barcode_mismatch(&[a(0, 0), None], &[a(0, 0), a(1, 0)]).as_deref(), Some("frame 1: expected (1, 0), got no barcode"));
        assert!(barcode_mismatch(&[a(0, 0)], &[a(0, 0), a(1, 0)]).is_some());
    }

    #[test]
    fn wav_round_trip_rms_and_steps() {
        let d = crate::refs::Scratch::new("wav-test");
        std::fs::create_dir_all(&d).unwrap();
        let samples: Vec<f32> = (0..9600).map(|i| if i < 4800 { 0.5 } else { -0.25 }).collect();
        let a = Audio { rate: 48_000, channels: 2, samples };
        let p = d.join("t.wav");
        write_wav(&p, &a).unwrap();
        let b = read_wav(&p).unwrap();
        assert_eq!((b.rate, b.channels, b.samples.len()), (48_000, 2, 9600));
        let m = mono(&b);
        let rms = rms_db_windows(&m, 48_000, 0.05);
        assert_eq!(rms.len(), 2);
        assert!((rms[0] - 20.0 * 0.5f64.log10()).abs() < 0.01);
        assert!(max_step(&m, 0, m.len()) > 0.7);
        assert!(rms_mismatch(&rms, &rms, 0.5).is_none());
        assert!(rms_mismatch(&rms, &[rms[0], rms[1] + 1.0], 0.5).is_some());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn png16_compares_the_low_byte_and_alpha_that_png8_cannot_see() {
        let a: Image16 = image::ImageBuffer::from_pixel(8, 8, image::Rgba([0x4000, 0x8000, 0xC000, 0x4000]));
        let mut b = a.clone();
        // Only the low byte of one alpha sample differs.
        b.put_pixel(3, 3, image::Rgba([0x4000, 0x8000, 0xC000, 0x4001]));
        let strict = Thresholds::cpu().with(Some(&serde_json::json!({"maxDiff": 0}))).unwrap();
        let m16 = frame_metrics16(&a, &b).unwrap();
        assert!(!m16.exact);
        assert_eq!(m16.max_diff, 1.0);
        assert!(!strict.misses(&m16).is_empty(), "a strict png16 check must fail");
        assert!(strict.misses(&m16).iter().any(|s| s.contains("max channel diff")), "{:?}", strict.misses(&m16));
        // The same frames at 8 bits (png8) are identical and pass the same strict check.
        let m8 = frame_metrics(&to_rgba8(&a), &to_rgba8(&b)).unwrap();
        assert!(m8.exact);
        assert!(strict.misses(&m8).is_empty());
        // Without `maxDiff` the default thresholds forgive one 16-bit step, and PSNR is in the same dB as 8-bit.
        assert!(Thresholds::cpu().misses(&m16).is_empty());
        // A real alpha change (the same on RGB at 8 bits) is caught by the default thresholds too.
        let mut c = a.clone();
        for p in c.pixels_mut() {
            p[3] = 0x8000;
        }
        let m = frame_metrics16(&a, &c).unwrap();
        assert!(!Thresholds::cpu().misses(&m).is_empty(), "alpha is compared: {m:?}");
        assert!(frame_metrics16(&a, &image::ImageBuffer::from_pixel(4, 4, image::Rgba([0u16; 4]))).is_err());
    }

    /// A deterministic signal: tones at 440 Hz (left) plus `noise` of seeded white noise.
    fn signal(n: usize, noise: f32, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let u = ((s >> 8) & 0xFFFF) as f32 / 65535.0 * 2.0 - 1.0;
                0.3 * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin() + noise * u
            })
            .collect()
    }

    #[test]
    fn spectral_distance_is_zero_for_identical_audio() {
        let x = signal(24_000, 0.001, 1);
        assert_eq!(spectral_distance(&x, &x, 48_000).unwrap(), 0.0);
        // Too short for one window, or no rate, is an error rather than a silent zero.
        assert!(spectral_distance(&x[..1000], &x[..1000], 48_000).is_err());
        assert!(spectral_distance(&x, &x, 0).is_err());
        // The shorter signal sets the length.
        assert_eq!(spectral_distance(&x, &x[..12_000], 48_000).unwrap(), 0.0);
    }

    #[test]
    fn spectral_distance_grows_with_noise() {
        let clean = signal(24_000, 0.0, 1);
        let (light, heavy) = (signal(24_000, 0.003, 2), signal(24_000, 0.03, 3));
        let (d1, d2) = (spectral_distance(&clean, &light, 48_000).unwrap(), spectral_distance(&clean, &heavy, 48_000).unwrap());
        assert!(d1 > 0.0 && d2 > d1, "{d1} {d2}");
        // 20 dB more noise is roughly 20 dB more in the empty bins that dominate the distance.
        assert!(d2 > 10.0, "{d2}");
        // The distance is symmetric, and a dropped band shows: a signal with its tone gone is far.
        assert!((spectral_distance(&heavy, &clean, 48_000).unwrap() - d2).abs() < 1e-9);
        let silent = vec![0.0f32; 24_000];
        assert!(spectral_distance(&clean, &silent, 48_000).unwrap() > 3.0);
    }

    #[test]
    fn alpha_check_catches_a_dropped_alpha() {
        let band = (8u32, 4u32, 6u32, 6u32);
        let plate = RgbaImage::from_fn(32, 16, |x, y| {
            let inside = x >= band.0 && x < band.0 + band.2 && y >= band.1 && y < band.1 + band.3;
            image::Rgba([10, 20, 30, if inside { 128 } else { 255 }])
        });
        assert_eq!(alpha_mismatch(&plate, &plate, band, 2), None);
        // Off by the tolerance in the band is fine, one more is not.
        let mut near = plate.clone();
        near.get_pixel_mut(9, 5)[3] = 130;
        assert_eq!(alpha_mismatch(&plate, &near, band, 2), None);
        near.get_pixel_mut(9, 5)[3] = 131;
        assert!(alpha_mismatch(&plate, &near, band, 2).is_some_and(|m| m.contains("band pixel 9,5")));
        // An opaque copy (the alpha was dropped on the way) fails on the band.
        let opaque = RgbaImage::from_fn(32, 16, |x, y| image::Rgba([plate.get_pixel(x, y)[0], 20, 30, 255]));
        let m = alpha_mismatch(&plate, &opaque, band, 2).expect("an opaque copy must fail");
        assert!(m.contains("band pixel 8,4") && m.contains("128"), "{m}");
        // Transparency outside the band fails too ("opaque elsewhere").
        let mut hole = plate.clone();
        hole.get_pixel_mut(0, 0)[3] = 0;
        assert!(alpha_mismatch(&plate, &hole, band, 2).is_some_and(|m| m.contains("outside the band")));
        // A plate without a transparent band proves nothing; a different size is a mismatch.
        let solid = RgbaImage::from_pixel(32, 16, image::Rgba([1, 2, 3, 255]));
        assert!(alpha_mismatch(&solid, &solid, band, 2).is_some_and(|m| m.contains("nothing to check")));
        assert!(alpha_mismatch(&plate, &RgbaImage::new(8, 8), band, 2).is_some());
    }

    #[test]
    fn eight_bit_share_tells_an_8_bit_ramp_from_a_10_bit_one() {
        // A grey ramp over 320 columns (the plate's), and decodes of it:
        // through 8 bits, through 10 bits (limited range, 876 levels), and each with ±1.5 10-bit
        // codes of noise (a lossy codec) and a level offset.
        let img = |f: &dyn Fn(u32, u32) -> f32| {
            let mut img = effectcraft_raster::Image::new(320, 8);
            for y in 0..8u32 {
                for x in 0..320u32 {
                    let v = f(x, y);
                    img.data[(y * 320 + x) as usize] = [v, v, v, 1.0];
                }
            }
            img
        };
        let fine = |x: u32| x as f32 / 319.0;
        let q = |v: f32, levels: f32| (v * levels).round() / levels;
        let noise = |x: u32, y: u32| {
            let s = (x * 7919 + y * 104_729).wrapping_mul(2_654_435_761);
            ((s >> 16) as f32 / 65535.0 * 2.0 - 1.0) * 1.5 / 876.0
        };
        let plate = img(&|x, _| fine(x));
        let rect = (0, 0, 320, 8);
        let eight = eight_bit_share(&plate, &img(&|x, _| q(fine(x), 255.0)), rect).expect("a ramp");
        let ten = eight_bit_share(&plate, &img(&|x, _| q(fine(x), 876.0)), rect).expect("a ramp");
        assert!((eight - 1.0).abs() < 1e-6, "{eight}");
        assert!(ten.abs() < 0.15, "{ten}");
        let eight = eight_bit_share(&plate, &img(&|x, y| q(fine(x), 255.0) + noise(x, y) + 0.002), rect).expect("a ramp");
        let ten = eight_bit_share(&plate, &img(&|x, y| q(fine(x), 876.0) + noise(x, y) + 0.002), rect).expect("a ramp");
        assert!(eight > 0.8 && ten < 0.2, "8-bit {eight}, 10-bit {ten}");
        // An 8-bit file posing as 10-bit (8-bit samples written as
        // limited-range 10-bit codes, 876 levels, then codec noise) is caught too.
        let posing = eight_bit_share(&plate, &img(&|x, y| q(q(fine(x), 255.0), 876.0) + noise(x, y)), rect).expect("a ramp");
        assert!(posing > 0.8, "8 bits in 10-bit codes: {posing}");
        // An 8-bit ramp spread over many 10-bit codes by codec noise: the count the old check
        // used (more than 256 distinct codes) passes it, the share does not.
        let mut codes = std::collections::BTreeSet::new();
        let noisy8 = img(&|x, y| q(fine(x), 255.0) + noise(x, y));
        for p in &noisy8.data {
            codes.insert((p[0].clamp(0.0, 1.0) * 1023.0).round() as u32);
        }
        assert!(codes.len() > 256, "{} codes", codes.len());
        assert!(eight_bit_share(&plate, &noisy8, rect).is_some_and(|b| b > 0.8));
        // The plate itself carries no staircase; premultiplied colour is read straight.
        assert!(eight_bit_share(&plate, &plate, rect).is_some_and(|b| b.abs() < 1e-9));
        let mut half_alpha = img(&|x, _| fine(x) * 0.5);
        for p in &mut half_alpha.data {
            p[3] = 0.5;
        }
        assert!(eight_bit_share(&plate, &half_alpha, rect).is_some_and(|b| b.abs() < 1e-6));
        // Too few columns, or a flat field (no steps to see), say nothing.
        assert_eq!(eight_bit_share(&plate, &plate, (0, 0, 10, 8)), None);
        let flat = img(&|_, _| 0.5);
        assert_eq!(eight_bit_share(&flat, &flat, rect), None);
    }

    #[test]
    fn click_alignment_reads_a_shift() {
        // 1.5 s of tone with a 5 ms noise click at 1.000 s.
        let mut x = signal(72_000, 0.0, 1);
        let mut s = 7u32;
        for v in &mut x[48_000..48_240] {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            *v += 0.6 * (((s >> 8) & 0xFFFF) as f32 / 65535.0 * 2.0 - 1.0);
        }
        assert!(click_shift_ms(&x, &x, 48_000, 1.0, 0.05).unwrap().abs() < 0.01);
        // The same signal 24 samples (0.5 ms) late reads +0.5 ms, 48 samples early -1 ms.
        let late: Vec<f32> = std::iter::repeat_n(0.0, 24).chain(x.iter().copied()).collect();
        let shift = click_shift_ms(&x, &late, 48_000, 1.0, 0.05).unwrap();
        assert!((shift - 0.5).abs() < 0.05, "{shift}");
        let early: Vec<f32> = x[48..].to_vec();
        let shift = click_shift_ms(&x, &early, 48_000, 1.0, 0.05).unwrap();
        assert!((shift + 1.0).abs() < 0.05, "{shift}");
        // An echo after the click (a lossy codec's post-echo) leaves it where it is: the energy
        // centroid read +1.3 ms here.
        let (tone, mut echo) = (signal(72_000, 0.0, 1), x.clone());
        for n in 48_000..48_240 {
            echo[n + 192] += 0.7 * (x[n] - tone[n]);
        }
        let shift = click_shift_ms(&x, &echo, 48_000, 1.0, 0.05).unwrap();
        assert!(shift.abs() < 0.05, "{shift}");
        // The tone alone has no click to find.
        assert_eq!(click_shift_ms(&x, &tone, 48_000, 1.0, 0.05), None);
    }
}
