//! `effectcraft-cli upscale-bench run`: the classic (no-AI) upscalers side by side.
//!
//! `upscale-bench run --out DIR [--data DIR] [--clip FILE [--frames N] [--clip-start S]]
//! [--methods v1,v2] [--ai m1,m2] [--n RUNS] [--max-side N]`
//!
//! Each original (generated stills; `--data`: the PNGs of a folder, line art; `--clip`: frames of
//! a movie, live action, read only) is box-downscaled ×2 and ×4, upscaled back by every variant
//! ([`VARIANTS`], `effectcraft_effects::upscale_classic`; `--ai`: installed AI upscalers through
//! the ML worker, never downloaded), and scored against the original: PSNR and SSIM (the retime
//! bench's frozen definitions), edge sharpness ([`SHARP_V1`]), ringing ([`RING_V1`]) and the
//! median time per output megapixel. A sheet PNG per original and factor shows the busiest crop
//! of the original and every variant at 2× zoom, in the report's column order.

use std::path::{Path, PathBuf};
use std::time::Instant;

use effectcraft_effects::upscale_classic::{self, Method};
use effectcraft_raster::Image;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::{Args, Failure, write_line};
use crate::retime_bench::metrics::{SSIM_V1, luma, psnr, ssim};

const USAGE: &str =
    "upscale-bench run --out DIR [--data DIR] [--clip FILE [--frames N] [--clip-start S]] [--methods v1,v2] [--ai m1,m2] [--n RUNS] [--max-side N]";

pub const SHARP_V1: &str =
    "sharp-v1: mean Sobel/8 luma gradient of the result over the original's edge pixels (original's Sobel/8 > 0.05), divided by the original's";
pub const RING_V1: &str = "ring-v1: mean luma overshoot (8-bit levels) past the original's 7x7 min/max (both sides of the edge: blur stays inside, over- and undershoot do not), over the original's edge pixels and the pixels within 2 of them; ring% = share of them over 2 levels";

/// The classic variants: (name, resample, sharpening after it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variant {
    pub name: &'static str,
    pub method: Method,
    pub post: Post,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Post {
    None,
    /// `ai_filters::cas` at 0.5 (CAS Sharpen 50).
    Cas,
    /// `upscale_classic::sharpen` at its default.
    Robust,
}

pub const VARIANTS: &[Variant] = &[
    Variant { name: "bicubic", method: Method::Bicubic, post: Post::None },
    Variant { name: "lanczos3", method: Method::Lanczos3, post: Post::None },
    Variant { name: "lanczos3+cas", method: Method::Lanczos3, post: Post::Cas },
    Variant { name: "lanczos3ar", method: Method::Lanczos3Clamped, post: Post::None },
    Variant { name: "lanczos3ar+cas", method: Method::Lanczos3Clamped, post: Post::Cas },
    Variant { name: "lanczos3ar+rcas", method: Method::Lanczos3Clamped, post: Post::Robust },
    Variant { name: "ewa", method: Method::Ewa, post: Post::None },
    Variant { name: "ewa+cas", method: Method::Ewa, post: Post::Cas },
    Variant { name: "ewa+rcas", method: Method::Ewa, post: Post::Robust },
    Variant { name: "easu", method: Method::Easu, post: Post::None },
    Variant { name: "easu+cas", method: Method::Easu, post: Post::Cas },
    Variant { name: "easu+rcas", method: Method::Easu, post: Post::Robust },
    Variant { name: "edi", method: Method::Edi, post: Post::None },
    Variant { name: "edi+cas", method: Method::Edi, post: Post::Cas },
    Variant { name: "edi+rcas", method: Method::Edi, post: Post::Robust },
];

/// `low` × `f` by variant `v` (the original's size: `low` × f exactly).
pub fn run_variant(v: &Variant, low: &Image, f: u32) -> Image {
    let (w, h) = (low.width * f, low.height * f);
    let out = upscale_classic::resample(low, v.method, w, h, f64::from(f), 1.0);
    match v.post {
        Post::None => out,
        Post::Cas => effectcraft_effects::ai_filters::cas(&out, 0.5),
        Post::Robust => upscale_classic::sharpen(&out, upscale_classic::DEFAULT_SHARPNESS),
    }
}

/// One original: its name, its content kind (`animation`, `live`, `synthetic`) and pixels.
pub struct Source {
    pub name: String,
    pub kind: &'static str,
    pub img: Image,
}

/// `img` cropped (centred) to a multiple of 4 per side, at most `max` per side.
pub fn crop4(img: &Image, max: u32) -> Image {
    let w = (img.width.min(max) / 4) * 4;
    let h = (img.height.min(max) / 4) * 4;
    let (x0, y0) = ((img.width - w) / 2, (img.height - h) / 2);
    let mut out = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            out.set(x, y, img.get(i64::from(x0 + x), i64::from(y0 + y)));
        }
    }
    out
}

/// `img` (sides divisible by `f`) averaged over `f × f` blocks.
pub fn box_down(img: &Image, f: u32) -> Image {
    let (w, h) = (img.width / f, img.height / f);
    let mut out = Image::new(w, h);
    let n = (f * f) as f32;
    out.data.par_chunks_mut(w.max(1) as usize).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = [0.0f32; 4];
            for j in 0..f {
                for i in 0..f {
                    let p = img.get(i64::from(x as u32 * f + i), i64::from(y as u32 * f + j));
                    for c in 0..4 {
                        a[c] += p[c];
                    }
                }
            }
            *o = a.map(|v| v / n);
        }
    });
    out
}

/// Sobel / 8 gradient magnitude of a luma plane `w` wide (edges repeated).
pub fn sobel(l: &[f32], w: usize, h: usize) -> Vec<f32> {
    let at = |x: i64, y: i64| l[(y.clamp(0, h as i64 - 1) as usize) * w + x.clamp(0, w as i64 - 1) as usize];
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1);
            (gx * gx + gy * gy).sqrt() / 8.0
        })
        .collect()
}

/// The edge threshold of [`SHARP_V1`] / [`RING_V1`].
const EDGE: f32 = 0.05;

/// [`SHARP_V1`], [`RING_V1`] (mean levels, share in %) of `out` against `orig` (same size).
pub fn edge_scores(orig: &Image, out: &Image) -> Result<(f64, f64, f64), String> {
    if orig.width != out.width || orig.height != out.height || orig.is_empty() {
        return Err(format!("size mismatch: {}x{} vs {}x{}", orig.width, orig.height, out.width, out.height));
    }
    let (w, h) = (orig.width as usize, orig.height as usize);
    let (lo, lr) = (luma(orig), luma(out));
    let (go, gr) = (sobel(&lo, w, h), sobel(&lr, w, h));
    let edge: Vec<bool> = go.iter().map(|g| *g > EDGE).collect();
    let (mut so, mut sr) = (0.0f64, 0.0f64);
    for i in 0..w * h {
        if edge[i] {
            so += f64::from(go[i]);
            sr += f64::from(gr[i]);
        }
    }
    let sharp = if so > 0.0 { sr / so } else { 1.0 };
    // The pixels within 2 of an edge pixel (Chebyshev).
    let near = |x: usize, y: usize| {
        let (x0, x1, y0, y1) = (x.saturating_sub(2), (x + 2).min(w - 1), y.saturating_sub(2), (y + 2).min(h - 1));
        (y0..=y1).any(|yy| (x0..=x1).any(|xx| edge[yy * w + xx]))
    };
    let ov: Vec<Option<f32>> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if !near(x, y) {
                return None;
            }
            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
            for yy in y.saturating_sub(3)..=(y + 3).min(h - 1) {
                for xx in x.saturating_sub(3)..=(x + 3).min(w - 1) {
                    mn = mn.min(lo[yy * w + xx]);
                    mx = mx.max(lo[yy * w + xx]);
                }
            }
            let v = lr[i];
            Some((v - mx).max(mn - v).max(0.0) * 255.0)
        })
        .collect();
    let (mut s, mut n, mut over) = (0.0f64, 0usize, 0usize);
    for v in ov.into_iter().flatten() {
        s += f64::from(v);
        n += 1;
        over += usize::from(v > 2.0);
    }
    Ok((sharp, if n > 0 { s / n as f64 } else { 0.0 }, if n > 0 { 100.0 * over as f64 / n as f64 } else { 0.0 }))
}

// ---------------------------------------------------------------- generated originals

fn hash(x: i64, y: i64, seed: u64) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ seed;
    v ^= v >> 33;
    v = v.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    v ^= v >> 33;
    (v >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth value noise at `(x, y)` with cell `cell`.
fn value_noise(x: f32, y: f32, cell: f32, seed: u64) -> f32 {
    let (u, v) = (x / cell, y / cell);
    let (i, j) = (u.floor(), v.floor());
    let (fx, fy) = (u - i, v - j);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (i, j) = (i as i64, j as i64);
    let a = hash(i, j, seed) + (hash(i + 1, j, seed) - hash(i, j, seed)) * s(fx);
    let b = hash(i, j + 1, seed) + (hash(i + 1, j + 1, seed) - hash(i, j + 1, seed)) * s(fx);
    a + (b - a) * s(fy)
}

/// 4×4 supersampled shading of `f(x, y) -> rgb` (anti-aliased edges, as a camera or a renderer
/// draws them).
fn shade(w: u32, h: u32, f: &(dyn Fn(f32, f32) -> [f32; 3] + Sync)) -> Image {
    let mut img = Image::new(w, h);
    img.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = [0.0f32; 3];
            for j in 0..4 {
                for i in 0..4 {
                    let c = f(x as f32 + (i as f32 + 0.5) / 4.0, y as f32 + (j as f32 + 0.5) / 4.0);
                    for k in 0..3 {
                        a[k] += c[k] / 16.0;
                    }
                }
            }
            *o = [a[0], a[1], a[2], 1.0];
        }
    });
    img
}

/// The generated originals: a zone plate, line art (outlined shapes, strokes at angles, small
/// glyph-like marks over flat fills) and a natural-like texture (fractal noise, soft gradients and
/// a few soft-edged objects).
pub fn generated(size: u32) -> Vec<Source> {
    let s = size as f32;
    let zone = shade(size, size, &|x, y| {
        let (dx, dy) = (x - s / 2.0, y - s / 2.0);
        let v = 0.5 + 0.5 * ((dx * dx + dy * dy) * std::f32::consts::PI / (1.6 * s)).cos();
        [v, v, v]
    });
    let line = shade(size, size, &|x, y| {
        let (u, v) = (x / s, y / s);
        let mut c = if v > 0.7 { [0.62, 0.52, 0.36] } else { [0.55 + 0.3 * v, 0.75 + 0.1 * v, 0.95] };
        let ink = [0.1, 0.08, 0.15];
        // A filled, outlined ellipse.
        let (ex, ey) = ((u - 0.35) / 0.18, (v - 0.45) / 0.26);
        let r = (ex * ex + ey * ey).sqrt();
        if r < 1.0 {
            c = if u > 0.38 { [0.75, 0.25, 0.3] } else { [0.9, 0.35, 0.38] };
        }
        if (r - 1.0).abs() * 0.2 * s < 2.2 {
            c = ink;
        }
        // A rotated outlined square.
        let (a, b) = ((u - 0.72) + (v - 0.35), (v - 0.35) - (u - 0.72));
        let m = a.abs().max(b.abs());
        if m < 0.17 {
            c = [0.95, 0.85, 0.4];
        }
        if (m - 0.17).abs() * s < 1.6 {
            c = ink;
        }
        // Strokes at several angles, 1 to 3 pixels wide.
        for (k, ang) in [0.05f32, 0.3, 0.6, 1.0, 1.35].iter().enumerate() {
            let (cx, cy) = (0.12 + 0.18 * k as f32, 0.85);
            let d = ((u - cx) * ang.sin() - (v - cy) * ang.cos()).abs() * s;
            let along = ((u - cx) * ang.cos() + (v - cy) * ang.sin()).abs();
            if along < 0.07 && d < 0.5 + 0.5 * k as f32 {
                c = ink;
            }
        }
        // Glyph-like marks: small rings and bars.
        for k in 0..6 {
            let (gx, gy) = (0.55 + 0.07 * k as f32, 0.72);
            let rr = ((u - gx).powi(2) + (v - gy).powi(2)).sqrt() * s;
            if (rr - 6.0).abs() < 1.2 || (k % 2 == 0 && (u - gx).abs() * s < 1.0 && (v - gy).abs() * s < 9.0) {
                c = ink;
            }
        }
        c
    });
    let tex = shade(size, size, &|x, y| {
        let mut n = 0.0;
        let mut amp = 0.5;
        let mut cell = 64.0;
        for o in 0..7 {
            n += amp * value_noise(x, y, cell, 7 + o);
            amp *= 0.8;
            cell /= 2.0;
        }
        let n = n / 1.8; // Fine detail (cells down to 1 pixel) nearly as strong as the coarse.
        let base = [0.25 + 0.5 * n, 0.3 + 0.45 * n * (y / s), 0.2 + 0.3 * n];
        // Soft-edged objects (a lens's blur of a couple of pixels).
        let (dx, dy) = (x - 0.3 * s, y - 0.3 * s);
        let t = ((dx * dx + dy * dy).sqrt() - 0.15 * s) / 1.5;
        let k = 1.0 / (1.0 + t.exp());
        let leaf = [0.85, 0.8, 0.7];
        let (bx, by) = ((x - 0.7 * s).abs(), (y - 0.65 * s).abs());
        let t2 = (bx.max(by) - 0.12 * s) / 0.8;
        let k2 = 1.0 / (1.0 + t2.exp());
        let dark = [0.08, 0.1, 0.12];
        [0, 1, 2].map(|i| {
            let v = base[i] + (leaf[i] - base[i]) * k;
            v + (dark[i] - v) * k2
        })
    });
    vec![
        Source { name: "zoneplate".into(), kind: "synthetic", img: zone },
        Source { name: "lineart".into(), kind: "animation", img: line },
        Source { name: "texture".into(), kind: "live", img: tex },
    ]
}

// ---------------------------------------------------------------- the run

/// One scored result.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub source: String,
    pub kind: String,
    pub factor: u32,
    pub variant: String,
    pub psnr: f64,
    pub ssim: f64,
    pub sharp: f64,
    pub ring: f64,
    pub ring_pct: f64,
    /// Median milliseconds per output megapixel.
    pub ms_mp: f64,
    pub error: Option<String>,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// The top-left of the `n × n` crop of `img` with the most edge energy (on a coarse grid).
pub fn busiest(img: &Image, n: u32) -> (u32, u32) {
    let (w, h) = (img.width as usize, img.height as usize);
    if img.width <= n || img.height <= n {
        return (0, 0);
    }
    let g = sobel(&luma(img), w, h);
    let step = (n / 4).max(1);
    let mut best = (0.0f64, 0u32, 0u32);
    let mut y = 0;
    while y + n <= img.height {
        let mut x = 0;
        while x + n <= img.width {
            let mut s = 0.0f64;
            for yy in (y..y + n).step_by(2) {
                for xx in (x..x + n).step_by(2) {
                    s += f64::from(g[yy as usize * w + xx as usize]);
                }
            }
            if s > best.0 {
                best = (s, x, y);
            }
            x += step;
        }
        y += step;
    }
    (best.1, best.2)
}

/// The sheet: each image's `n × n` crop at `(x, y)`, 2× nearest, side by side with 4-pixel gaps.
pub fn sheet(imgs: &[&Image], x: u32, y: u32, n: u32) -> Image {
    let tile = n * 2;
    let w = imgs.len() as u32 * (tile + 4);
    let mut out = Image::new(w.max(1), tile);
    for (k, img) in imgs.iter().enumerate() {
        let ox = k as u32 * (tile + 4);
        for yy in 0..tile {
            for xx in 0..tile {
                let p = img.get(i64::from(x + xx / 2), i64::from(y + yy / 2));
                out.set(ox + xx, yy, p);
            }
        }
    }
    out
}

fn save_png(img: &Image, path: &Path) -> Result<(), String> {
    let rgba = image::RgbaImage::from_raw(img.width, img.height, img.to_rgba8()).ok_or("an image of the wrong size")?;
    rgba.save(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_png(path: &Path) -> Result<Image, String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgba8();
    Ok(Image::from_rgba8(img.width(), img.height(), img.as_raw()))
}

/// Up to `max` PNGs of `dir`, evenly spaced in name order.
fn data_sources(dir: &Path, max: usize) -> Result<Vec<Source>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no PNG files", dir.display()));
    }
    let n = files.len().min(max.max(1));
    let pick: Vec<&PathBuf> = (0..n).filter_map(|i| files.get(i * files.len() / n)).collect();
    let set = dir.file_name().map_or_else(|| "data".to_string(), |s| s.to_string_lossy().into_owned());
    pick.into_iter()
        .map(|p| {
            let stem = p.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            Ok(Source { name: format!("{set}/{stem}"), kind: "animation", img: load_png(p)? })
        })
        .collect()
}

/// `n` frames of the movie at `path`, evenly spaced from `start` seconds (read only).
fn clip_sources(path: &Path, n: usize, start: f64) -> Result<Vec<Source>, String> {
    let footage = effectcraft_media::probe(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !footage.has_video {
        return Err(format!("{}: no video", path.display()));
    }
    let pool = effectcraft_media::MediaPool::new();
    let dur = footage.duration.seconds();
    let start = start.clamp(0.0, (dur - 0.1).max(0.0));
    let span = (dur - start).max(0.0);
    let stem = path.file_stem().map_or_else(|| "clip".to_string(), |s| s.to_string_lossy().into_owned());
    (0..n.max(1))
        .map(|i| {
            let t = start + span * (i as f64 + 0.5) / n.max(1) as f64;
            let img =
                pool.frame_at(&footage, effectcraft_engine::time::Tick::from_seconds_f64(t)).map_err(|e| format!("{} at {t:.2} s: {e}", path.display()))?;
            Ok(Source { name: format!("{stem}@{t:.1}s"), kind: "live", img: (*img).clone() })
        })
        .collect()
}

/// An AI upscaler through the installed restorer (`None`: not available).
fn ai_upscale(model: &str, low: &Image, f: u32) -> Option<Image> {
    let r = effectcraft_effects::ai_filters::restorer()?;
    let out = r.upscale(model, u8::try_from(f).ok()?, low)?;
    (out.width == low.width * f && out.height == low.height * f).then_some(out)
}

fn score(orig: &Image, out: &Image, row: &mut Row) -> Result<(), String> {
    row.psnr = psnr(out, orig)?;
    row.ssim = ssim(out, orig)?;
    let (s, r, rp) = edge_scores(orig, out)?;
    (row.sharp, row.ring, row.ring_pct) = (s, r, rp);
    Ok(())
}

/// The mean of each column over `rows` (the ones without an error).
fn mean_row(rows: &[&Row]) -> Row {
    let ok: Vec<&&Row> = rows.iter().filter(|r| r.error.is_none()).collect();
    let n = ok.len().max(1) as f64;
    let m = |f: &dyn Fn(&Row) -> f64| ok.iter().map(|r| f(r)).sum::<f64>() / n;
    Row {
        psnr: m(&|r| r.psnr),
        ssim: m(&|r| r.ssim),
        sharp: m(&|r| r.sharp),
        ring: m(&|r| r.ring),
        ring_pct: m(&|r| r.ring_pct),
        ms_mp: m(&|r| r.ms_mp),
        ..Row::default()
    }
}

/// The Markdown summary: per content kind and factor, every variant's means.
pub fn summary(rows: &[Row], variants: &[String]) -> String {
    let mut s = String::new();
    s.push_str(&format!("Metrics: {}; {SSIM_V1}; {SHARP_V1}; {RING_V1}; ms/MP = median per output megapixel.\n\n", crate::retime_bench::metrics::PSNR_V1));
    let mut kinds: Vec<&str> = rows.iter().map(|r| r.kind.as_str()).collect();
    kinds.sort();
    kinds.dedup();
    for kind in kinds {
        for f in [2u32, 4] {
            let here: Vec<&Row> = rows.iter().filter(|r| r.kind == kind && r.factor == f).collect();
            if here.is_empty() {
                continue;
            }
            let mut sources: Vec<&str> = here.iter().map(|r| r.source.as_str()).collect();
            sources.sort();
            sources.dedup();
            s.push_str(&format!(
                "### {kind} ×{f} ({} originals)\n\n| variant | PSNR | SSIM | sharp | ring | ring % | ms/MP |\n|---|---|---|---|---|---|---|\n",
                sources.len()
            ));
            for v in variants {
                let vr: Vec<&Row> = here.iter().copied().filter(|r| &r.variant == v).collect();
                if vr.is_empty() {
                    continue;
                }
                if vr.iter().all(|r| r.error.is_some()) {
                    let e = vr.iter().find_map(|r| r.error.clone()).unwrap_or_default();
                    s.push_str(&format!("| {v} | not run: {e} | | | | | |\n"));
                    continue;
                }
                let m = mean_row(&vr);
                s.push_str(&format!("| {v} | {:.2} | {:.4} | {:.3} | {:.2} | {:.1} | {:.1} |\n", m.psnr, m.ssim, m.sharp, m.ring, m.ring_pct, m.ms_mp));
            }
            s.push('\n');
        }
    }
    s
}

fn row_json(r: &Row) -> Value {
    json!({
        "source": r.source, "kind": r.kind, "factor": r.factor, "variant": r.variant,
        "psnr": r.psnr, "ssim": r.ssim, "sharp": r.sharp, "ring": r.ring, "ringPct": r.ring_pct,
        "msPerMp": r.ms_mp, "error": r.error,
    })
}

fn run_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let usage = |what: &str| Failure::Usage(format!("upscale-bench run needs {what}\n{USAGE}"));
    let out_dir = PathBuf::from(args.opt("--out").ok_or_else(|| usage("--out"))?);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let runs = args.num("--n")?.unwrap_or(3.0).clamp(1.0, 20.0) as usize;
    let max_side = args.num("--max-side")?.unwrap_or(1920.0).clamp(16.0, 8192.0) as u32;
    let variants: Vec<Variant> = match args.opt("--methods") {
        Some(list) => {
            let mut v = vec![];
            for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                v.push(*VARIANTS.iter().find(|x| x.name == name).ok_or_else(|| Failure::Usage(format!("unknown method {name}\n{USAGE}")))?);
            }
            v
        }
        None => VARIANTS.to_vec(),
    };
    let ai: Vec<String> = args.opt("--ai").map(|a| a.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default();
    if !ai.is_empty() {
        // The desktop app's AI settings and the shared ML worker (started by the first request).
        let cfg = effectcraft_host::config_dir();
        let settings = cfg.as_deref().and_then(|d| std::fs::read_to_string(d.join("ai.json")).ok());
        effectcraft_aibridge::install(effectcraft_aibridge::parse_settings(settings.as_deref()));
        effectcraft_aibridge::worker::MlHost::ensure_installed(cfg.as_deref());
    }
    let mut sources = generated(512);
    if let Some(d) = args.opt("--data") {
        sources.extend(data_sources(Path::new(d), 4)?);
    }
    if let Some(c) = args.opt("--clip") {
        let n = args.num("--frames")?.unwrap_or(4.0).clamp(1.0, 32.0) as usize;
        let start = args.num("--clip-start")?.unwrap_or(0.0);
        sources.extend(clip_sources(Path::new(c), n, start)?);
    }
    let mut names: Vec<String> = variants.iter().map(|v| v.name.to_string()).collect();
    names.extend(ai.iter().map(|m| format!("ai:{m}")));
    let mut rows = vec![];
    for (si, src) in sources.iter().enumerate() {
        let orig = crop4(&src.img, max_side);
        if orig.width < 16 || orig.height < 16 {
            continue;
        }
        for f in [2u32, 4] {
            let low = box_down(&orig, f);
            let mp = f64::from(orig.width) * f64::from(orig.height) / 1e6;
            let mut outs: Vec<Image> = vec![];
            for v in &variants {
                let mut row = Row { source: src.name.clone(), kind: src.kind.to_string(), factor: f, variant: v.name.to_string(), ..Row::default() };
                let mut times = vec![];
                let mut out = Image::new(0, 0);
                for _ in 0..runs {
                    let t = Instant::now();
                    out = run_variant(v, &low, f);
                    times.push(t.elapsed().as_secs_f64() * 1000.0 / mp);
                }
                row.ms_mp = median(times);
                if let Err(e) = score(&orig, &out, &mut row) {
                    row.error = Some(e);
                }
                say!(
                    "{} ×{f} {}: PSNR {:.2} SSIM {:.4} sharp {:.3} ring {:.2} ({:.1} %) {:.1} ms/MP",
                    src.name,
                    v.name,
                    row.psnr,
                    row.ssim,
                    row.sharp,
                    row.ring,
                    row.ring_pct,
                    row.ms_mp
                );
                rows.push(row);
                outs.push(out);
            }
            for m in &ai {
                let mut row = Row { source: src.name.clone(), kind: src.kind.to_string(), factor: f, variant: format!("ai:{m}"), ..Row::default() };
                let mut times = vec![];
                let mut got = None;
                for _ in 0..runs {
                    let t = Instant::now();
                    got = ai_upscale(m, &low, f);
                    times.push(t.elapsed().as_secs_f64() * 1000.0 / mp);
                    if got.is_none() {
                        break;
                    }
                }
                match got {
                    Some(out) => {
                        row.ms_mp = median(times);
                        if let Err(e) = score(&orig, &out, &mut row) {
                            row.error = Some(e);
                        }
                        outs.push(out);
                    }
                    None => row.error = Some("not installed or not running".into()),
                }
                say!(
                    "{} ×{f} ai:{m}: PSNR {:.2} SSIM {:.4} sharp {:.3} ring {:.2} {:.1} ms/MP {}",
                    src.name,
                    row.psnr,
                    row.ssim,
                    row.sharp,
                    row.ring,
                    row.ms_mp,
                    row.error.as_deref().unwrap_or("")
                );
                rows.push(row);
            }
            let n = 160.min(orig.width).min(orig.height);
            let (x, y) = busiest(&orig, n);
            let mut tiles: Vec<&Image> = vec![&orig];
            tiles.extend(outs.iter());
            save_png(&sheet(&tiles, x, y, n), &out_dir.join(format!("sheet_{si:02}_x{f}.png")))?;
        }
    }
    let mut md = String::from("# upscale-bench\n\n");
    md.push_str(&format!("Sheets `sheet_NN_xF.png` (crop at 2x): original, then {}.\n\n", names.join(", ")));
    for (si, s) in sources.iter().enumerate() {
        md.push_str(&format!("- {si:02}: {} ({}, {}x{})\n", s.name, s.kind, s.img.width, s.img.height));
    }
    md.push('\n');
    md.push_str(&summary(&rows, &names));
    std::fs::write(out_dir.join("report.md"), &md).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let report = json!({
        "metrics": [crate::retime_bench::metrics::PSNR_V1, SSIM_V1, SHARP_V1, RING_V1],
        "classicVersion": upscale_classic::VERSION,
        "rows": rows.iter().map(row_json).collect::<Vec<_>>(),
    });
    std::fs::write(out_dir.join("report.json"), serde_json::to_string_pretty(&report).unwrap_or_default())
        .map_err(|e| format!("{}: {e}", out_dir.display()))?;
    if json_out {
        say!("{report}");
    } else {
        say!("{md}");
    }
    Ok(())
}

/// `upscale-bench …` (see the module docs).
pub fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    match args.pos.first().map(String::as_str) {
        Some("run") => run_cmd(args, json_out),
        _ => Err(Failure::Usage(USAGE.into())),
    }
}

#[cfg(test)]
#[path = "upscale_bench_tests.rs"]
mod tests;
