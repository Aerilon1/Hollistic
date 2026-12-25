//! `matteRefine`: Remove Background's
//! soft edges, a trimap-based matting network on one frame (`effectcraft_ml_protocol::matte`).
//!
//! The network is ViTMatte small (MIT) as an ONNX export (`model-export\vitmatte`, no public
//! download): one input `[1, 4, H, W]` (straight RGB normalised as `(x − 0.5) / 0.5`, then the
//! trimap / 255), sides padded to a multiple of 32 with zeros, one output `[1, 1, H, W]` alpha in
//! 0-1, as Hugging Face's `ViTMatteImageProcessor` / `VitMatteForImageMatting` take and give.
//!
//! Above 1080p the frame runs as [`MATTE_TILE`] tiles overlapping by [`MATTE_OVERLAP`] ([`tiles`],
//! [`blend`]: weights ramp linearly across each overlap, so tile edges never show); a tile with no
//! unknown pixel doesn't run. Known pixels keep the trimap's value. The session stays loaded for
//! the pass's next frames; the host unloads it when the pass ends (`unload`, pins kept: B37).

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{
    DEFAULT_MATTE_MODEL, MATTE_MODELS, MATTE_OVERLAP, MATTE_TILE, MATTE_TILE_ABOVE, MATTE_UNKNOWN, MatteRefineParams, MatteRefineReply,
};
use half::f16;

use super::onnx::{self, Elem, OnnxModel, Planes};
use crate::engine::{Engine, Job, JobError};

/// The sides the network takes are multiples of this.
pub const PAD: usize = 32;

/// The model `m` names (absent: [`DEFAULT_MATTE_MODEL`]), if it is one of [`MATTE_MODELS`].
pub fn known(m: Option<&str>) -> Option<&'static str> {
    let m = m.map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_MATTE_MODEL);
    MATTE_MODELS.iter().copied().find(|c| *c == m)
}

fn model_of(m: Option<&str>) -> Result<&'static str, JobError> {
    known(m).ok_or_else(|| JobError::bad_request(format!("unknown matting model \"{}\" (known: {})", m.unwrap_or_default(), MATTE_MODELS.join(", "))))
}

/// The size the network runs at for a `w × h` frame (a tile above 1080p): the cost table's bucket.
pub fn run_size(w: u32, h: u32) -> (u32, u32) {
    if u64::from(w) * u64::from(h) > MATTE_TILE_ABOVE { (w.min(MATTE_TILE), h.min(MATTE_TILE)) } else { (w, h) }
}

/// The tiles `[x0, y0, x1, y1)` covering a `w × h` frame with side `tile` overlapping by
/// `overlap` (one tile when `tile` is 0 or the frame fits).
pub fn tiles(w: usize, h: usize, tile: usize, overlap: usize) -> Vec<[usize; 4]> {
    if tile == 0 || (w <= tile && h <= tile) {
        return vec![[0, 0, w, h]];
    }
    let starts = |n: usize| -> Vec<usize> {
        if n <= tile {
            return vec![0];
        }
        let step = tile.saturating_sub(overlap).max(1);
        let mut v: Vec<usize> = (0..).map(|k| k * step).take_while(|s| s + tile < n).collect();
        v.push(n - tile);
        v.dedup();
        v
    };
    let (xs, ys) = (starts(w), starts(h));
    ys.iter().flat_map(|y| xs.iter().map(move |x| [*x, *y, (*x + tile).min(w), (*y + tile).min(h)])).collect()
}

/// One axis' blend weight at `i` of a tile spanning `[a, b)` of `0..n`: from each side that has a
/// neighbour, (almost) nothing over the overlap's outer quarter (where the network sees the tile's
/// edge), then a linear ramp to 1 over its middle half (never 0, so every pixel is covered).
fn ramp(i: usize, a: usize, b: usize, n: usize, overlap: usize) -> f32 {
    let o = overlap.max(4) as f32;
    let (margin, span) = (o / 4.0, o / 2.0);
    let side = |d: f32| ((d - margin) / span).clamp(0.0, 1.0);
    let mut wgt = 1.0f32;
    if a > 0 {
        wgt = wgt.min(side((i - a) as f32 + 0.5));
    }
    if b < n {
        wgt = wgt.min(side((b - i) as f32 - 0.5));
    }
    wgt.max(1e-4)
}

/// The alpha (0-1) of a `w × h` frame with trimap `tri`: `run` makes a tile's alpha (row-major,
/// its own size) for each tile with an unknown pixel; overlaps are blended. Known pixels keep the
/// trimap. Returns the alpha and the tiles run.
pub fn blend(
    w: usize,
    h: usize,
    tri: &[u8],
    tile: usize,
    overlap: usize,
    mut run: impl FnMut([usize; 4]) -> Result<Vec<f32>, JobError>,
) -> Result<(Vec<f32>, u32), JobError> {
    if tri.len() != w * h {
        return Err(JobError::bad_request(format!("the trimap isn't {w}×{h}")));
    }
    let mut acc = vec![0.0f32; w * h];
    let mut wsum = vec![0.0f32; w * h];
    let mut ran = 0u32;
    for t in tiles(w, h, tile, overlap) {
        let [x0, y0, x1, y1] = t;
        if !(y0..y1).any(|y| tri[y * w + x0..y * w + x1].contains(&MATTE_UNKNOWN)) {
            continue;
        }
        let a = run(t)?;
        let tw = x1 - x0;
        if a.len() != tw * (y1 - y0) {
            return Err(JobError::internal(format!("a {tw}×{} tile came back with {} values", y1 - y0, a.len())));
        }
        ran += 1;
        for y in y0..y1 {
            let wy = ramp(y, y0, y1, h, overlap);
            for x in x0..x1 {
                let wgt = wy * ramp(x, x0, x1, w, overlap);
                let i = y * w + x;
                acc[i] += a[(y - y0) * tw + (x - x0)] * wgt;
                wsum[i] += wgt;
            }
        }
    }
    let out = (0..w * h)
        .map(|i| match tri[i] {
            MATTE_UNKNOWN if wsum[i] > 0.0 => (acc[i] / wsum[i]).clamp(0.0, 1.0),
            MATTE_UNKNOWN => 0.5,
            t => f32::from(t) / 255.0,
        })
        .collect();
    Ok((out, ran))
}

/// The network's input for the tile `[x0, y0, x1, y1)` of a `w`-wide packed float16 RGB frame and
/// its trimap: `[1, 4, ph, pw]` (sides padded to [`PAD`] with zeros) and `(pw, ph)`.
pub fn input(frame: &[f16], tri: &[u8], w: usize, t: [usize; 4]) -> (Vec<f32>, (usize, usize)) {
    let [x0, y0, x1, y1] = t;
    let (tw, th) = (x1 - x0, y1 - y0);
    let (pw, ph) = (onnx::pad_to(tw, PAD), onnx::pad_to(th, PAD));
    let plane = pw * ph;
    let mut v = vec![0.0f32; 4 * plane];
    for y in 0..th {
        for x in 0..tw {
            let i = (y0 + y) * w + x0 + x;
            let o = y * pw + x;
            for c in 0..3 {
                let s = frame.get(i * 3 + c).map_or(0.0, |v| v.to_f32()).clamp(0.0, 1.0);
                v[c * plane + o] = (s - 0.5) / 0.5;
            }
            v[3 * plane + o] = f32::from(tri.get(i).copied().unwrap_or(0)) / 255.0;
        }
    }
    (v, (pw, ph))
}

/// The network on one tile: its alpha (row-major, the tile's size, 0-1).
fn infer(m: &OnnxModel, frame: &[f16], tri: &[u8], w: usize, t: [usize; 4]) -> Result<Vec<f32>, JobError> {
    let (v, (pw, ph)) = input(frame, tri, w, t);
    let planes = match m.elem {
        Elem::F16 => Planes::F16(v.iter().map(|x| f16::from_f32(*x)).collect()),
        Elem::F32 => Planes::F32(v),
    };
    let name = m.inputs.first().map(|i| i.name.clone()).ok_or_else(|| JobError::internal(format!("{}: the graph has no input", m.id)))?;
    let [x0, y0, x1, y1] = t;
    let (tw, th) = (x1 - x0, y1 - y0);
    m.run_view(&[(name.as_str(), &planes, vec![1, 4, ph, pw])], |shape, out| {
        if shape.iter().product::<usize>() < pw * ph {
            return Err(JobError::internal(format!("{}: output {shape:?} for a {pw}×{ph} input", m.id)));
        }
        Ok((0..tw * th).map(|i| out.at((i / tw) * pw + i % tw).clamp(0.0, 1.0)).collect())
    })?
}

/// What a missing matting model says (no public download: the export, the file, and its
/// `runtime.json` registry entry). it named the file only, but the worker
/// runs a registered model only, so a user who copied the file still got this message.
pub fn not_installed(model: &str) -> String {
    let file = effectcraft_ml_protocol::MATTE_FILES.iter().find(|(m, _)| *m == model).map_or("matting/<model>.onnx", |(_, f)| f);
    format!(
        "the matting model {model} isn't installed: export it (model-export\\vitmatte), put it in the frame weights folder as {file} and add {{\"id\": \"{model}\", \"file\": \"{file}\", \"base\": \"frameWeights\", \"kind\": \"onnx\"}} to the model list runtime.json's \"registry\" names"
    )
}

/// `matteRefine`: see the module docs.
pub fn refine(engine: &Engine, job: &Job, p: &MatteRefineParams) -> Result<MatteRefineReply, JobError> {
    let t0 = Instant::now();
    let model = model_of(p.model.as_deref())?;
    super::cutout::check_size(p.width, p.height)?;
    if p.frame.trim().is_empty() || p.trimap.trim().is_empty() || p.alpha.trim().is_empty() {
        return Err(JobError::bad_request("matteRefine needs a frame, a trimap and an alpha file"));
    }
    let (w, h) = (p.width as usize, p.height as usize);
    let tri = std::fs::read(Path::new(&p.trimap)).map_err(|e| JobError::bad_request(format!("{}: {e}", p.trimap)))?;
    if tri.len() != w * h {
        return Err(JobError::bad_request(format!("{}: {} bytes, expected a {w}×{h} trimap", p.trimap, tri.len())));
    }
    let write = |a: &[f32]| -> Result<(), JobError> {
        let bytes: Vec<u8> = a.iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect();
        onnx::write_exchange_file(Path::new(&p.alpha), &bytes).map_err(|e| JobError::internal(format!("{}: {e}", p.alpha)))
    };
    if !tri.contains(&MATTE_UNKNOWN) {
        write(&tri.iter().map(|t| f32::from(*t) / 255.0).collect::<Vec<_>>())?;
        return Ok(MatteRefineReply {
            alpha: p.alpha.clone(),
            width: p.width,
            height: p.height,
            tiles: 0,
            model: model.into(),
            provider: String::new(),
            ms: 0.0,
        });
    }
    if engine.registry.get(model).is_none() {
        return Err(JobError::missing_model(not_installed(model)));
    }
    let frame = onnx::read_frame(Path::new(&p.frame), w, h, 3)?;
    let session = onnx::load_with(engine, model, onnx::FRAME_ARENA)?;
    job.check()?;
    let tile = match p.tile {
        Some(t) => t as usize,
        None if (w as u64) * (h as u64) > MATTE_TILE_ABOVE => MATTE_TILE as usize,
        None => 0,
    };
    let (alpha, tiles) = blend(w, h, &tri, tile, MATTE_OVERLAP as usize, |t| {
        job.check()?;
        infer(&session, &frame, &tri, w, t)
    })?;
    write(&alpha)?;
    Ok(MatteRefineReply {
        alpha: p.alpha.clone(),
        width: p.width,
        height: p.height,
        tiles,
        model: model.into(),
        provider: session.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
#[path = "tests_matting.rs"]
mod tests;
