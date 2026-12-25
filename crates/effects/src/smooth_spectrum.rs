//! Smooth Spectrum, an audio spectrum drawn as one smooth, flowing curve: a filled
//! shape on one or both sides of a line or circle, an outline, or both.
//!
//! Audio Spectrum only makes a smooth blob with thousands of bands drawn as thick overlapping
//! strokes, which is slow. Here the spectrum is measured on a fine frequency grid (between FFT
//! bins below one bin per cell, averaged above), smoothed across frequency, held with a release
//! over time and drawn as a Catmull-Rom curve. The fill is tested per pixel against the curve;
//! the outline uses the shared segment rasteriser.

use std::f64::consts::PI;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::generate3::{Seg, fft, poly_segs, raster_segs};
use crate::util::premul;
use crate::{Buf, EffectCtx, EffectSpec, col, num, p, popup, slider};

pub const ID: &str = "ec.generate.smoothspectrum";

/// The audio visualisers. On an audio-only layer they draw on a transparent canvas the size of
/// the comp, so the audio layer works like a solid (`effectcraft_render::audio_canvas`).
pub const AUDIO_VISUALISERS: &[&str] = &["ec.generate.audiospectrum", "ec.generate.audiowaveform", ID, crate::pinfield::ID]; // 1110 Pin Field

/// A new visualiser `g` on a layer whose effects (`earlier`, by id) already
/// hold one composites on the original: both draw on transparent, so it would erase the first.
pub fn composite_over_earlier<'a>(g: &mut effectcraft_project::PropGroup, mut earlier: impl Iterator<Item = &'a str>) {
    if AUDIO_VISUALISERS.contains(&g.match_id.as_str())
        && earlier.any(|id| AUDIO_VISUALISERS.contains(&id))
        && let Some(p) = g.get_mut("compositeOnOriginal")
    {
        p.value = Value::Bool(true);
    }
}

/// The layer of `layers` a new visualiser on a layer without sound
/// reads: the music (sound and no picture; the longest of several, so a short sting doesn't win
/// over the song), else the only layer with sound; None when there is no clear choice. A muted
/// layer (its Audio switch off, or its audio track muted) is no choice.
pub fn music_layer(project: &effectcraft_project::Project, layers: &effectcraft_project::Layers) -> Option<effectcraft_project::LayerId> {
    use effectcraft_project::edit_sequence::{source_has_audio, source_has_video};
    let sound: Vec<&effectcraft_project::Layer> = layers.iter().filter(|l| l.switches.audio && source_has_audio(project, l)).collect();
    let music = sound.iter().filter(|l| !source_has_video(project, l));
    // The first of the longest.
    let longest = music.fold(None::<&&effectcraft_project::Layer>, |best, l| match best {
        Some(b) if b.out_point - b.in_point >= l.out_point - l.in_point => Some(b),
        _ => Some(l),
    });
    match (longest, sound.as_slice()) {
        (Some(l), _) => Some(l.id),
        (None, [only]) => Some(only.id),
        _ => None,
    }
}

/// A new Audio Spectrum / Audio Waveform `g` on a layer `size` px big
/// without sound of its own (`own_sound` false; on a sound layer the renderer reads that layer)
/// reads `music`; and a new Audio Spectrum starts as bars up to 300 px high (at 1080 px) along a
/// line in the lower third ([`spectrum_line`]), not a 50 px line across the middle where titles sit.
pub fn visualiser_defaults(g: &mut effectcraft_project::PropGroup, size: [f64; 2], music: Option<effectcraft_project::LayerId>, own_sound: bool) {
    // Hollistic: Pin Field 3D's audio modes too: it has no Audio Source, so without a layer picked
    // "Spectrum across X" was a flat sheet.
    if g.match_id == crate::pinfield::ID
        && !own_sound
        && let (Some(m), Some(p)) = (music, g.get_mut("audioLayer"))
        && p.value == Value::Layer(None)
    {
        p.value = Value::Layer(Some(m.0));
        return;
    }
    let spectrum = g.match_id == "ec.generate.audiospectrum";
    if !(spectrum || g.match_id == "ec.generate.audiowaveform") {
        return;
    }
    if !own_sound
        && let (Some(m), Some(p)) = (music, g.get_mut("audioLayer"))
        && p.value == Value::Layer(None)
    {
        p.value = Value::Layer(Some(m.0));
    }
    if !spectrum || !(size[0] > 0.0 && size[1] > 0.0) {
        return;
    }
    if let Some(p) = g.get_mut("maximumHeight") {
        p.value = Value::Scalar((300.0 * size[1] / 1080.0).round().max(1.0));
    }
    let y = spectrum_line(size);
    for (id, x) in [("startPoint", 0.1), ("endPoint", 0.9)] {
        if let Some(p) = g.get_mut(id) {
            p.value = pt(x * size[0], y * size[1]);
        }
    }
}

/// The height fraction of a new Audio Spectrum's line on a layer
/// `size` px big: just above the band where captions sit by default (bottom-anchored: their margin
/// and two lines of subtitles; a line at 90 % ran along the captions' bottom, its bars through
/// them), else (captions placed higher: a vertical comp's 65 %) at 90 %. Kept in the lower third.
pub fn spectrum_line(size: [f64; 2]) -> f64 {
    use effectcraft_project::captions::{Anchor, Mode, Placement, Rules, Style};
    let (w, h) = (size[0].round().max(1.0) as u32, size[1].round().max(1.0) as u32);
    let at = Placement::for_comp(w, h);
    if at.anchor != Anchor::Bottom {
        return 0.9;
    }
    let st = Style::for_comp(Mode::Long, w, h);
    let band = f64::from(Rules::for_mode(Mode::Long).lines) * st.size * st.leading;
    (1.0 - at.margin_y - band - 0.02).clamp(0.67, 0.9)
}

const RATE: u32 = 48_000;
/// Cells of the analysis grid across the frequency axis.
const GRID: usize = 1024;
/// Most analysis windows the release looks back over.
const MAX_WINDOWS: usize = 48;

// The popups' choices (saved by index: append only).
/// Layout's choices (`layout`).
pub const LAYOUTS: &[&str] = &["Line", "Circle"];
/// Side's choices (`side`).
pub const SIDES: &[&str] = &["Up / Outward", "Down / Inward", "Both (Mirrored)"];
/// Style's choices (`style`).
pub const STYLES: &[&str] = &["Fill", "Line", "Fill & Line"];
/// Frequency Scale's choices (`frequencyScale`).
pub const FREQUENCY_SCALES: &[&str] = &["Logarithmic", "Linear"];
/// Mirror's choices (`mirror`).
pub const MIRRORS: &[&str] = &["Off", "Bass in Center", "Treble in Center"];

fn pt(x: f64, y: f64) -> Value {
    Value::Vec2([x, y])
}

fn pct(d: f64) -> (Value, ParamUi) {
    (num(d), slider(0.0, 100.0, 0.0, 100.0, 1))
}

pub fn specs() -> Vec<EffectSpec> {
    let check = |id: &'static str, name: &'static str, v: bool| p(id, name, Value::Bool(v), ParamUi::Checkbox);
    let percent = |id: &'static str, name: &'static str, d: f64| {
        let (v, ui) = pct(d);
        p(id, name, v, ui)
    };
    vec![EffectSpec {
        id: ID,
        name: "Smooth Spectrum",
        category: "Generate",
        params: vec![
            p("audioLayer", "Audio Layer", Value::Layer(None), ParamUi::Layer),
            p("layout", "Layout", Value::Enum(0), popup(LAYOUTS)),
            p("startPoint", "Start Point", pt(0.1, 0.75), ParamUi::Point),
            p("endPoint", "End Point", pt(0.9, 0.75), ParamUi::Point),
            p("center", "Center", pt(0.5, 0.5), ParamUi::Point),
            p("radius", "Radius", num(200.0), slider(0.0, 10000.0, 0.0, 1000.0, 1)),
            p("side", "Side", Value::Enum(0), popup(SIDES)),
            p("style", "Style", Value::Enum(0), popup(STYLES)),
            p("startFrequency", "Start Frequency", num(30.0), slider(1.0, 24000.0, 1.0, 2000.0, 0)),
            p("endFrequency", "End Frequency", num(5000.0), slider(1.0, 24000.0, 100.0, 16000.0, 0)),
            p("frequencyScale", "Frequency Scale", Value::Enum(0), popup(FREQUENCY_SCALES)),
            p("mirror", "Mirror", Value::Enum(0), popup(MIRRORS)),
            p("frequencyBands", "Frequency Bands", num(64.0), slider(2.0, 1024.0, 2.0, 256.0, 0)),
            percent("smoothness", "Smoothness", 35.0),
            p("maximumHeight", "Maximum Height", num(200.0), slider(0.0, 10000.0, 0.0, 1000.0, 1)),
            p("minimumHeight", "Minimum Height", num(0.0), slider(0.0, 1000.0, 0.0, 50.0, 1)),
            p("gain", "Gain (dB)", num(0.0), slider(-60.0, 60.0, -24.0, 24.0, 1)),
            p("dynamicRange", "Dynamic Range (dB)", num(60.0), slider(6.0, 120.0, 12.0, 96.0, 1)),
            p("trebleBoost", "Treble Boost (dB/octave)", num(3.0), slider(-12.0, 12.0, -6.0, 12.0, 1)),
            p("audioDuration", "Audio Duration (milliseconds)", num(90.0), slider(5.0, 2000.0, 10.0, 500.0, 1)),
            p("release", "Release (milliseconds)", num(150.0), slider(0.0, 5000.0, 0.0, 1000.0, 1)),
            p("audioOffset", "Audio Offset (milliseconds)", num(0.0), slider(-30000.0, 30000.0, -1000.0, 1000.0, 1)),
            percent("taperEnds", "Taper Ends", 10.0),
            p("fillColor", "Fill Color", col(0.25, 0.65, 1.0), ParamUi::Color),
            percent("fillOpacity", "Fill Opacity", 100.0),
            p("lineColor", "Line Color", col(1.0, 1.0, 1.0), ParamUi::Color),
            percent("lineOpacity", "Line Opacity", 100.0),
            p("lineThickness", "Line Thickness", num(4.0), slider(0.0, 1000.0, 0.0, 50.0, 2)),
            p("edgeSoftness", "Edge Softness", num(0.0), slider(0.0, 500.0, 0.0, 50.0, 1)),
            check("compositeOnOriginal", "Composite On Original", false),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// Effect Controls shows the controls of the chosen layout and style only.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    if let Some(s) = crate::visualiser::shown(param, e) {
        return s; // Audio Layer only with Audio Source ▸ Audio Layer
    }
    let circle = e("layout") == 1;
    let (fill, line) = match e("style") {
        0 => (true, false),
        1 => (false, true),
        _ => (true, true),
    };
    match param {
        "startPoint" | "endPoint" => !circle,
        "center" | "radius" => circle,
        "fillColor" | "fillOpacity" => fill,
        "lineColor" | "lineOpacity" | "lineThickness" => line,
        _ => true,
    }
}

/// Level (0..1) across the frequency axis, [`GRID`] cells from Start to End Frequency, before
/// smoothing. `None` without an audio layer.
fn analyse(ctx: &EffectCtx) -> Option<Vec<f64>> {
    let pr = ctx.params;
    let win = ((pr.f("audioDuration") / 1000.0 * RATE as f64) as usize).clamp(64, 1 << 16);
    let range = pr.f("dynamicRange").max(1.0);
    // Release: the level falls through the whole dynamic range over this time (fast attack,
    // linear-in-dB decay, like a meter). Older windows are measured and faded by their age.
    let release = (pr.f("release") / 1000.0 * RATE as f64).max(0.0);
    // Counted in f64 (a huge release saturated to usize::MAX and overflowed).
    let windows = if release > 0.0 { ((release / (win as f64 * 0.5)).ceil() + 1.0).min(MAX_WINDOWS as f64) as usize } else { 1 };
    // Windows overlap by at least half, so no sound slips between them (a very long release on a
    // short window looks back as far as MAX_WINDOWS reach).
    let hop = if windows > 1 { ((release / (windows - 1) as f64) as usize).clamp(1, win / 2) } else { 0 };
    let span = win + hop * (windows - 1);
    // The newest window is centred on the frame time.
    let end = ctx.env.comp_time + pr.f("audioOffset") / 1000.0 + win as f64 / RATE as f64 * 0.5;
    let s = crate::visualiser::samples(ctx, end - span as f64 / RATE as f64, span, RATE)?; // Audio Source
    let mono: Vec<f64> = (0..span).map(|i| (*s.get(2 * i).unwrap_or(&0.0) as f64 + *s.get(2 * i + 1).unwrap_or(&0.0) as f64) * 0.5).collect();
    let hann: Vec<f64> = (0..win).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (win - 1) as f64).cos()).collect();
    // A full-scale sine reads as amplitude 1 (0 dB).
    let norm = 2.0 / hann.iter().sum::<f64>();
    let nyq = RATE as f64 * 0.5;
    let f0 = pr.f("startFrequency").clamp(1.0, nyq - 1.0);
    let f1 = pr.f("endFrequency").max(f0 + 1.0).min(nyq);
    let log = pr.e("frequencyScale") == 0;
    let freq = |x: f64| if log { f0 * (f1 / f0).powf(x) } else { f0 + (f1 - f0) * x };
    // Cell edges and centres (Hz) of the frequency grid.
    let edges: Vec<f64> = (0..=GRID).map(|j| freq(j as f64 / GRID as f64)).collect();
    let centres: Vec<f64> = (0..GRID).map(|j| freq((j as f64 + 0.5) / GRID as f64)).collect();
    // Each window's power on the grid. The newest is zero-padded 4× so reading between bins
    // follows the true (windowed) spectrum; older windows, faded by the release, need less (2×).
    let grids: Vec<Vec<f64>> = (0..windows)
        .into_par_iter()
        .map(|k| {
            let n = (win * if k == 0 { 4 } else { 2 }).next_power_of_two();
            let age = hop * k;
            let off = span - win - age;
            let mut re = vec![0.0; n];
            let mut im = vec![0.0; n];
            for (i, w) in hann.iter().enumerate() {
                re[i] = mono[off + i] * w;
            }
            fft(&mut re, &mut im);
            let fade = if release > 0.0 { 10f64.powf(-range * age as f64 / release / 10.0) } else { 1.0 };
            let last = n / 2;
            let power: Vec<f64> = (0..=last).map(|b| (re[b] * re[b] + im[b] * im[b]) * norm * norm * fade).collect();
            let hz = RATE as f64 / n as f64;
            let between = |bin: f64| {
                let x = bin.clamp(0.0, last as f64);
                let i = (x.floor() as usize).min(last - 1);
                let t = x - i as f64;
                power[i] * (1.0 - t) + power[i + 1] * t
            };
            (0..GRID)
                .map(|j| {
                    let (ba, bb) = (edges[j] / hz, edges[j + 1] / hz);
                    let (lo, hi) = (ba.ceil() as usize, (bb.floor() as usize).min(last));
                    // Narrow cells read between bins; wide ones average the bins they cover.
                    if bb - ba <= 1.0 || hi < lo { between(centres[j] / hz) } else { power[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64 }
                })
                .collect()
        })
        .collect();
    let (gain, tilt) = (pr.f("gain"), pr.f("trebleBoost"));
    Some(
        (0..GRID)
            .map(|j| {
                let pw = grids.iter().map(|g| g[j]).fold(0.0, f64::max);
                let db = 10.0 * pw.max(1e-20).log10() + gain + tilt * (centres[j] / 1000.0).log2();
                ((db + range) / range).clamp(0.0, 1.0)
            })
            .collect(),
    )
}

/// Gaussian blur of `v` (clamped edges), `sigma` in cells.
fn blur(v: &[f64], sigma: f64) -> Vec<f64> {
    if sigma < 0.3 {
        return v.to_vec();
    }
    let r = (sigma * 3.0).ceil() as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let sum: f64 = k.iter().sum();
    let n = v.len() as isize;
    (0..n).map(|i| (-r..=r).zip(&k).map(|(d, w)| v[(i + d).clamp(0, n - 1) as usize] * w).sum::<f64>() / sum).collect()
}

/// Catmull-Rom through `pts` (evenly spaced over 0..1) at `s`; the ends are reflected, so the
/// curve is flat there and a mirrored spectrum joins smoothly.
fn catmull(pts: &[f64], s: f64) -> f64 {
    let n = pts.len();
    if n < 2 {
        return pts.first().copied().unwrap_or(0.0);
    }
    let x = s.clamp(0.0, 1.0) * (n - 1) as f64;
    let i = (x.floor() as usize).min(n - 2);
    let t = x - i as f64;
    let last = n as isize - 1;
    let at = |k: isize| {
        let k = if k < 0 {
            -k
        } else if k > last {
            2 * last - k
        } else {
            k
        };
        pts[k.clamp(0, last) as usize]
    };
    let i = i as isize;
    let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
    let v = 0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t * t * t);
    v.max(0.0)
}

/// Spectrum control points (0..1): the smoothed grid averaged around each band.
fn bands(ctx: &EffectCtx, level: &[f64]) -> Vec<f64> {
    let pr = ctx.params;
    let smooth = blur(level, pr.f("smoothness").clamp(0.0, 100.0) / 100.0 * 0.06 * GRID as f64);
    let count = pr.f("frequencyBands").round().clamp(2.0, 1024.0) as usize;
    (0..count)
        .map(|i| {
            let c = i as f64 / (count - 1) as f64 * GRID as f64;
            let half = (GRID as f64 / (count - 1) as f64 * 0.5).max(0.5);
            let a = ((c - half).floor().max(0.0) as usize).min(GRID - 1);
            let b = ((c + half).ceil() as usize).clamp(a + 1, GRID);
            smooth[a..b].iter().sum::<f64>() / (b - a) as f64
        })
        .collect()
}

/// Curve height (buffer px) along the baseline, sampled at `count` evenly spaced positions
/// (`closed`: around a circle, the last sample not repeating the first).
fn heights(ctx: &EffectCtx, pts: &[f64], scale: f64, count: usize, closed: bool) -> Vec<f64> {
    let pr = ctx.params;
    let max_h = pr.f("maximumHeight").max(0.0) * scale;
    let min_h = pr.f("minimumHeight").max(0.0) * scale;
    let mirror = pr.e("mirror");
    let taper = pr.f("taperEnds").clamp(0.0, 100.0) / 200.0;
    (0..count)
        .map(|j| {
            let u = if closed { j as f64 / count as f64 } else { j as f64 / (count - 1) as f64 };
            let s = match mirror {
                1 => (2.0 * u - 1.0).abs(),
                2 => 1.0 - (2.0 * u - 1.0).abs(),
                _ => u,
            };
            let ends = if taper > 0.0 { smooth01(u / taper) * smooth01((1.0 - u) / taper) } else { 1.0 };
            (min_h + catmull(pts, s) * max_h) * ends
        })
        .collect()
}

fn smooth01(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Height and its slope (px per px of baseline) at `u` (0..1) of a sampled table.
fn sample(h: &[f64], u: f64, closed: bool, len: f64) -> (f64, f64) {
    let n = h.len();
    let span = if closed { n } else { n - 1 } as f64;
    let x = if closed { u.rem_euclid(1.0) * span } else { u.clamp(0.0, 1.0) * span };
    let i = (x.floor() as usize).min(if closed { n - 1 } else { n - 2 });
    let t = x - i as f64;
    let (a, b) = (h[i], h[if closed { (i + 1) % n } else { i + 1 }]);
    (a + (b - a) * t, (b - a) * span / len.max(1e-9))
}

fn over(dst: Px, src: Px) -> Px {
    let k = 1.0 - src[3];
    [src[0] + dst[0] * k, src[1] + dst[1] * k, src[2] + dst[2] * k, src[3] + dst[3] * k]
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let Some(level) = analyse(ctx) else { return b };
    let pr = ctx.params;
    let pts = bands(ctx, &level);
    let circle = pr.e("layout") == 1;
    let side = pr.e("side");
    let (fill, line) = match pr.e("style") {
        0 => (true, false),
        1 => (false, true),
        _ => (true, true),
    };
    let (w, h) = (b.img.width as usize, b.img.height as usize);
    let soft = pr.f("edgeSoftness").max(0.0) * b.scale;
    // Coverage over a signed distance (px, positive inside): 1 px antialiasing plus softness.
    let cov = |d: f64| (0.5 + d / (soft + 1.0)).clamp(0.0, 1.0);
    let edge = |d: f64| (0.5 + d).clamp(0.0, 1.0);
    // Baseline geometry: a line from start to end, or a circle starting at the top, clockwise.
    let (s, e) = (b.to_px(pr.v2("startPoint")), b.to_px(pr.v2("endPoint")));
    let c = b.to_px(pr.v2("center"));
    let radius = pr.f("radius").max(0.0) * b.scale;
    let (dx, dy) = (e.0 - s.0, e.1 - s.1);
    let len = if circle { 2.0 * PI * radius } else { (dx * dx + dy * dy).sqrt() };
    let composite = pr.b("compositeOnOriginal");
    if !len.is_finite() || len <= 1e-6 {
        if !composite {
            b.img.data.fill([0.0; 4]);
        }
        return b;
    }
    let dir = [dx / len, dy / len];
    // Up for a left-to-right line.
    let nrm = [dir[1], -dir[0]];
    let count = ((len / 1.5) as usize).clamp(64, 16384);
    let hs = heights(ctx, &pts, b.scale, count, circle);
    let base_at = |u: f64| -> ([f64; 2], [f64; 2]) {
        if circle {
            let (sn, cs) = (2.0 * PI * u).sin_cos();
            ([c.0 + sn * radius, c.1 - cs * radius], [sn, -cs])
        } else {
            ([s.0 + dx * u, s.1 + dy * u], nrm)
        }
    };
    let line_r = if line { (pr.f("lineThickness").max(0.0) * b.scale * 0.5).max(0.25) } else { 0.0 };
    // Only the drawing's bounding box is touched (buffer px, clipped to the buffer).
    let reach = hs.iter().copied().fold(0.0, f64::max) + line_r + soft + 2.0;
    let (lo, hi) = if circle {
        let r = radius + reach;
        ([c.0 - r, c.1 - r], [c.0 + r, c.1 + r])
    } else {
        let (a, z) = ([s.0 - dir[0] * 2.0, s.1 - dir[1] * 2.0], [e.0 + dir[0] * 2.0, e.1 + dir[1] * 2.0]);
        let xs = [a[0] + nrm[0] * reach, a[0] - nrm[0] * reach, z[0] + nrm[0] * reach, z[0] - nrm[0] * reach];
        let ys = [a[1] + nrm[1] * reach, a[1] - nrm[1] * reach, z[1] + nrm[1] * reach, z[1] - nrm[1] * reach];
        (
            [xs.iter().copied().fold(f64::MAX, f64::min), ys.iter().copied().fold(f64::MAX, f64::min)],
            [xs.iter().copied().fold(f64::MIN, f64::max), ys.iter().copied().fold(f64::MIN, f64::max)],
        )
    };
    let clip = |v: f64, max: usize| (v.max(0.0) as usize).min(max);
    let (x0, y0) = (clip(lo[0].floor(), w), clip(lo[1].floor(), h));
    let (x1, y1) = (clip(hi[0].ceil(), w).max(x0), clip(hi[1].ceil(), h).max(y0));
    let (bw, bh) = (x1 - x0, y1 - y0);
    // Outline: the curve's edge(s), on the GPU-shared segment rasteriser (bounding box px).
    let line_cov = if line {
        let mut segs: Vec<Seg> = Vec::new();
        let signs: &[f64] = match side {
            0 => &[1.0],
            1 => &[-1.0],
            _ => &[1.0, -1.0],
        };
        for &sg in signs {
            let curve: Vec<[f64; 2]> = (0..count)
                .map(|j| {
                    let u = if circle { j as f64 / count as f64 } else { j as f64 / (count - 1) as f64 };
                    let (q, n) = base_at(u);
                    let hh = if circle && sg < 0.0 { hs[j].min(radius) } else { hs[j] };
                    [q[0] + n[0] * hh * sg - x0 as f64, q[1] + n[1] * hh * sg - y0 as f64]
                })
                .collect();
            poly_segs(&curve, circle, line_r, 1.0, &mut segs);
        }
        Some(raster_segs(bw, bh, &segs, (1.0 - soft / line_r).clamp(0.0, 1.0)))
    } else {
        None
    };
    let fc = pr.color("fillColor");
    let lc = pr.color("lineColor");
    let fill_op = (pr.f("fillOpacity") / 100.0).clamp(0.0, 1.0) as f32;
    let line_op = (pr.f("lineOpacity") / 100.0).clamp(0.0, 1.0) as f32;
    // The pixel at buffer (x, y) over `base`; (bx, by) is its place in the bounding box.
    let shade = |x: usize, y: usize, bx: usize, by: usize, base: Px| -> Px {
        let (pxx, py) = (x as f64 + 0.5, y as f64 + 0.5);
        let mut out = base;
        if fill {
            let a = if circle {
                let (rx, ry) = (pxx - c.0, py - c.1);
                let v = (rx * rx + ry * ry).sqrt() - radius;
                // Farther from the circle than the tallest point: nothing to draw.
                if v.abs() > reach {
                    0.0
                } else {
                    let u = rx.atan2(-ry) / (2.0 * PI);
                    let (hh, slope) = sample(&hs, u, true, len);
                    let k = (1.0 + slope * slope).sqrt();
                    match side {
                        0 => cov((hh - v) / k) * edge(v),
                        1 => cov((hh.min(radius) + v) / k) * edge(-v),
                        _ => cov((if v < 0.0 { hh.min(radius) } else { hh } - v.abs()) / k),
                    }
                }
            } else {
                let (rx, ry) = (pxx - s.0, py - s.1);
                let along = rx * dir[0] + ry * dir[1];
                let v = rx * nrm[0] + ry * nrm[1];
                if along < -1.0 || along > len + 1.0 || v.abs() > reach {
                    0.0
                } else {
                    let (hh, slope) = sample(&hs, along / len, false, len);
                    let k = (1.0 + slope * slope).sqrt();
                    let ends = edge(along) * edge(len - along);
                    ends * match side {
                        0 => cov((hh - v) / k) * edge(v),
                        1 => cov((hh + v) / k) * edge(-v),
                        _ => cov((hh - v.abs()) / k),
                    }
                }
            };
            if a > 0.0 {
                out = over(out, premul([fc[0], fc[1], fc[2]], a as f32 * fill_op));
            }
        }
        if let Some(a) = line_cov.as_ref().and_then(|l| l.data.get(by * bw + bx)).copied()
            && a > 0.0
        {
            out = over(out, premul([lc[0], lc[1], lc[2]], a * line_op));
        }
        out
    };
    if composite {
        // Drawn over the layer: only the bounding box changes.
        b.img.data.par_chunks_mut(w.max(1)).enumerate().skip(y0).take(bh).for_each(|(y, row)| {
            for (bx, px) in row.iter_mut().enumerate().skip(x0).take(bw).map(|(x, p)| (x - x0, p)) {
                *px = shade(x0 + bx, y, bx, y - y0, *px);
            }
        });
    } else {
        // On transparency: the buffer shrinks to the bounding box (later effects, the
        // compositor and the GPU upload see only that).
        let mut img = Image::new(bw.max(1) as u32, bh.max(1) as u32);
        img.data.par_chunks_mut(bw.max(1)).enumerate().take(bh).for_each(|(by, row)| {
            for (bx, px) in row.iter_mut().enumerate().take(bw) {
                *px = shade(x0 + bx, y0 + by, bx, by, [0.0; 4]);
            }
        });
        b.img = img;
        b.offset = [b.offset[0] - x0 as f64, b.offset[1] - y0 as f64];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EffectEnv, EffectHost, LayerPixels, find, run_fx};
    use effectcraft_raster::Image;

    /// Audio of one sine (Hz, amplitude) per layer id; layer 2 is silent.
    struct Tone(f64, f32);
    impl EffectHost for Tone {
        fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
            None
        }
        fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let amp = if id == 2 { 0.0 } else { self.1 };
            Some(
                (0..frames)
                    .flat_map(|i| {
                        let v = (2.0 * PI * self.0 * (start + i as f64 / rate as f64)).sin() as f32 * amp;
                        [v, v]
                    })
                    .collect(),
            )
        }
    }

    fn run(host: &Tone, vals: &[(&str, Value)]) -> Image {
        let mut all = vec![("audioLayer", Value::Layer(Some(1)))];
        all.extend(vals.iter().cloned());
        let env = EffectEnv { host: Some(host), comp_time: 0.5, ..Default::default() };
        uncrop(run_fx(ID, &all, Image::new(200, 120), 0.5, env), 200, 120)
    }

    /// The effect's (possibly cropped) output placed on the full `w`×`h` layer.
    fn uncrop(b: Buf, w: u32, h: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..b.img.height {
            for x in 0..b.img.width {
                let (dx, dy) = (x as f64 - b.offset[0], y as f64 - b.offset[1]);
                if dx >= 0.0 && dy >= 0.0 && dx < w as f64 && dy < h as f64 {
                    img.set(dx as u32, dy as u32, b.img.get(x as i64, y as i64));
                }
            }
        }
        img
    }

    /// Top of the filled shape (first covered row from the top) in each column.
    fn tops(img: &Image) -> Vec<f64> {
        let h = img.height as i64;
        (0..img.width as i64).map(|x| (0..h).find(|&y| img.get(x, y)[3] > 0.5).map_or(h as f64, |y| y as f64)).collect()
    }

    #[test]
    fn a_tone_draws_a_smooth_hump_without_stair_steps() {
        let img = run(&Tone(440.0, 0.5), &[("maximumHeight", num(80.0)), ("frequencyBands", num(256.0))]);
        let t = tops(&img);
        let peak = t.iter().cloned().fold(f64::MAX, f64::min);
        assert!(peak < 75.0, "the tone rises well above the baseline (y 90): {peak}");
        // No flat plateaus: neighbouring columns on the hump's flanks differ.
        let hump: Vec<usize> = (1..t.len()).filter(|&i| t[i] < 88.0 && t[i - 1] < 88.0).collect();
        assert!(hump.len() > 12, "{}", hump.len());
        let flat = hump.iter().filter(|&&i| t[i] == t[i - 1]).count();
        assert!(flat * 3 < hump.len(), "{flat} of {} hump columns are flat steps", hump.len());
        // Smooth: the slope changes gradually (no step of more than a few px between columns).
        let worst = hump.iter().map(|&i| (t[i] - t[i - 1]).abs()).fold(0.0, f64::max);
        assert!(worst <= 6.0, "{worst}");
    }

    #[test]
    fn silence_draws_nothing_and_minimum_height_draws_a_bar() {
        let quiet = run(&Tone(440.0, 0.5), &[("audioLayer", Value::Layer(Some(2)))]);
        assert!(quiet.data.iter().all(|p| p[3] == 0.0));
        let bar = run(&Tone(440.0, 0.5), &[("audioLayer", Value::Layer(Some(2))), ("minimumHeight", num(6.0)), ("taperEnds", num(0.0))]);
        // A 6 px bar above the baseline at y 90.
        assert!(bar.get(100, 87)[3] > 0.9 && bar.get(100, 80)[3] == 0.0 && bar.get(100, 93)[3] == 0.0);
    }

    #[test]
    fn sides_styles_and_circle() {
        let host = Tone(300.0, 0.5);
        let down = run(&host, &[("side", Value::Enum(1))]);
        assert!((0..200).all(|x| (0..89).all(|y| down.get(x, y)[3] == 0.0)), "Down draws below the baseline only");
        assert!(down.data.iter().any(|p| p[3] > 0.9));
        // 300 Hz sits at x ≈ 92 on the default 30 Hz – 5 kHz log axis from x 20 to 180.
        let both = run(&host, &[("side", Value::Enum(2))]);
        let col = |img: &Image, x: i64| (0..img.height as i64).filter(|&y| img.get(x, y)[3] > 0.5).count();
        let up = run(&host, &[]);
        assert!(col(&up, 92) > 5 && col(&both, 92) > col(&up, 92) + 5, "mirrored is taller: {} vs {}", col(&both, 92), col(&up, 92));
        // Line only: the inside of the hump is empty.
        let line = run(&host, &[("style", Value::Enum(1)), ("lineThickness", num(2.0))]);
        assert!(line.data.iter().any(|p| p[3] > 0.9));
        let inside = (0..120).filter(|&y| up.get(92, y)[3] > 0.99 && line.get(92, y)[3] == 0.0).count();
        assert!(inside > 3, "{inside}");
        // Circle: something drawn around the centre, the centre itself empty.
        let ring = run(&host, &[("layout", Value::Enum(1)), ("radius", num(30.0)), ("maximumHeight", num(25.0)), ("taperEnds", num(0.0))]);
        assert_eq!(ring.get(100, 60)[3], 0.0);
        assert!(ring.data.iter().filter(|p| p[3] > 0.5).count() > 100);
    }

    #[test]
    fn controls_follow_layout_and_style() {
        let e = |id: &str| match id {
            "layout" => 1,
            "style" => 0,
            _ => 0,
        };
        assert!(shown("radius", &e) && !shown("startPoint", &e) && shown("fillColor", &e) && !shown("lineThickness", &e));
    }

    /// Without Composite On Original the output is cropped to the drawing; with it, the layer
    /// stays whole and only the drawing's box changes. Both show the same drawing.
    #[test]
    fn output_is_cropped_to_the_drawing() {
        let host = Tone(440.0, 0.5);
        let env = EffectEnv { host: Some(&host), comp_time: 0.5, ..Default::default() };
        let all = [("audioLayer", Value::Layer(Some(1))), ("maximumHeight", num(30.0))];
        let cropped = run_fx(ID, &all, Image::new(200, 120), 0.5, env);
        assert!(cropped.img.width < 200 && cropped.img.height < 60, "{}x{}", cropped.img.width, cropped.img.height);
        let mut over = all.to_vec();
        over.push(("compositeOnOriginal", Value::Bool(true)));
        let solid = Image::filled(200, 120, [0.0, 0.0, 0.0, 1.0]);
        let whole = run_fx(ID, &over, solid, 0.5, env);
        assert_eq!((whole.img.width, whole.img.height, whole.offset), (200, 120, [0.0, 0.0]));
        assert_eq!(whole.img.get(5, 5), [0.0, 0.0, 0.0, 1.0], "outside the drawing the layer is untouched");
        let flat = uncrop(cropped, 200, 120);
        let differs = (0..120).flat_map(|y| (0..200).map(move |x| (x, y))).filter(|&(x, y)| {
            let (a, b) = (flat.get(x, y), whole.img.get(x, y));
            // Over opaque black, the drawing's colour equals its premultiplied colour.
            (0..3).any(|i| (a[i] - b[i]).abs() > 1e-5)
        });
        assert_eq!(differs.count(), 0);
    }

    #[test]
    fn empty_buffers_and_extreme_settings_do_not_panic() {
        let host = Tone(440.0, 0.5);
        let env = EffectEnv { host: Some(&host), comp_time: 0.5, ..Default::default() };
        for size in [(0, 10), (10, 0), (1, 1)] {
            run_fx(ID, &[("audioLayer", Value::Layer(Some(1)))], Image::new(size.0, size.1), 0.5, env);
        }
        let extreme = [
            ("release", num(5000.0)),
            ("audioDuration", num(5.0)),
            ("startFrequency", num(24000.0)),
            ("endFrequency", num(1.0)),
            ("frequencyBands", num(2.0)),
            ("smoothness", num(100.0)),
            ("layout", Value::Enum(1)),
            ("radius", num(0.0)),
        ];
        let img = run(&host, &extreme);
        assert!(img.data.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }

    /// A Release far past the slider (an expression, a typed value) looks back over
    /// the most windows; the window count used to overflow (a panic in debug builds, no
    /// spectrum at all in release builds). NaN and infinite settings draw nothing or a shape.
    #[test]
    fn a_huge_release_still_draws_the_spectrum() {
        let host = Tone(440.0, 0.5);
        for release in [1e300, f64::INFINITY] {
            let img = run(&host, &[("release", num(release)), ("maximumHeight", num(80.0))]);
            let peak = tops(&img).into_iter().fold(f64::MAX, f64::min);
            assert!(peak < 75.0, "release {release}: {peak}");
        }
        for (k, v) in [("release", f64::NAN), ("audioDuration", f64::NAN), ("frequencyBands", f64::NAN), ("smoothness", f64::NAN), ("startFrequency", f64::NAN)]
        {
            let img = run(&host, &[(k, num(v))]);
            assert!(img.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{k}");
        }
    }

    /// Timing at 1920×1080 (`cargo test --release -p effectcraft-effects --lib smooth_spectrum::tests::timing -- --ignored --nocapture`).
    #[test]
    #[ignore = "bench: prints timings, run with --ignored --nocapture"]
    fn timing() {
        let host = Tone(440.0, 0.5);
        let env = EffectEnv { host: Some(&host), comp_time: 0.5, ..Default::default() };
        let cases: [(&str, Vec<(&str, Value)>); 5] = [
            ("fill", vec![]),
            ("line", vec![("style", Value::Enum(1))]),
            ("fill+line both", vec![("style", Value::Enum(2)), ("side", Value::Enum(2))]),
            ("circle", vec![("layout", Value::Enum(1)), ("radius", num(300.0))]),
            ("long release", vec![("release", num(2000.0))]),
        ];
        for (name, vals) in cases {
            let mut all = vec![("audioLayer", Value::Layer(Some(1)))];
            all.extend(vals);
            let t0 = std::time::Instant::now();
            let n = 20;
            for _ in 0..n {
                run_fx(ID, &all, Image::new(1920, 1080), 0.5, env);
            }
            println!("{name}: {:.2} ms/frame", t0.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
        let t0 = std::time::Instant::now();
        let params = crate::Params { values: find(ID).unwrap().params.iter().map(|p| (p.id.to_string(), crate::default_value(p, [1920.0, 1080.0]))).collect() };
        let mut params = params;
        params.values.insert("audioLayer".into(), Value::Layer(Some(1)));
        let ctx = EffectCtx { params: &params, time: 0.5, layer_size: [1920.0, 1080.0], seed: 1, adjustment: false, env };
        for _ in 0..20 {
            let _ = analyse(&ctx);
        }
        println!("analyse only: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3 / 20.0);
    }

    #[test]
    fn catmull_passes_through_points_and_stays_non_negative() {
        let pts = [0.0, 1.0, 0.0, 0.5];
        for (i, v) in pts.iter().enumerate() {
            assert!((catmull(&pts, i as f64 / 3.0) - v).abs() < 1e-9);
        }
        assert!((0..=300).all(|i| catmull(&pts, i as f64 / 300.0) >= 0.0));
    }
}
