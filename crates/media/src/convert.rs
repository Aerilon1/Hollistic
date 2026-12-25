//! Decoded pictures → compositor [`Image`]s (premultiplied f32 RGBA, sRGB/Rec.709-encoded values).
//!
//! Y'CbCr is converted with the matrix and range the stream signals (BT.601 / BT.709 / BT.2020,
//! limited or full), upsampling chroma bilinearly with centred siting (like ffmpeg's swscale,
//! which is also how most tools subsample when encoding).
//! Values stay gamma-encoded: like After Effects, footage pixels enter the working space as they
//! are encoded in the file. Alpha follows the footage's [`AlphaMode`] interpretation.

use effectcraft_project::{AlphaMode, Footage};
use effectcraft_raster::{Image, Px, quantize_px_u8};
use effectcraft_render::FloatCurve;
use effectcraft_render::disk_cache::Frame8;
use filmcraft_color::{Matrix, Range};
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
use rayon::prelude::*;

/// How to turn a (colour, alpha) sample into a premultiplied pixel.
#[derive(Clone, Copy)]
pub(crate) struct AlphaOp {
    mode: AlphaMode,
    matte: [f32; 3],
    /// How float values (linear light) are encoded: sRGB by default, a pure 2.4 power curve
    /// (Working Gamma 2.4), or not at all (Preserve RGB, Interpret As Linear Light).
    float: FloatCurve,
}

impl AlphaOp {
    pub(crate) fn new(mode: AlphaMode, matte: [f32; 3]) -> Self {
        Self { mode, matte, float: FloatCurve::Srgb }
    }
    /// The interpretation of footage `f`, float values handed over as `float` says (as stored
    /// under Preserve RGB, whatever it says).
    pub(crate) fn of(f: &Footage, float: FloatCurve) -> Self {
        let float = if f.preserve_rgb { FloatCurve::Linear } else { float };
        Self { float, ..Self::new(f.alpha, f.premul_color) }
    }
    /// How float values are encoded.
    pub(crate) fn float_curve(self) -> FloatCurve {
        self.float
    }
    /// A linear float value as the compositor takes it.
    #[inline(always)]
    fn float(self, v: f32) -> f32 {
        match self.float {
            FloatCurve::Srgb => encode(v),
            FloatCurve::Gamma24 => v.abs().powf(1.0 / 2.4).copysign(v),
            FloatCurve::Linear => v,
        }
    }
    /// `c` is the file's colour (straight or premultiplied as the mode says), `a` its alpha.
    #[inline(always)]
    fn apply(self, c: [f32; 3], a: f32) -> Px {
        match self.mode {
            AlphaMode::Ignore => [c[0], c[1], c[2], 1.0],
            AlphaMode::Straight => [c[0] * a, c[1] * a, c[2] * a, a],
            AlphaMode::Premultiplied => {
                // premultiplied against a matte colour m: c = s·a + m·(1−a) → s·a = c − m·(1−a)
                let k = 1.0 - a;
                let m = self.matte;
                let unmatte = |value: f32, matte: f32| {
                    let value = value - matte * k;
                    // `max` may retain negative zero depending on the platform. Keep
                    // clamped premultiplied samples bit-identical, including transparent RGB.
                    if value > 0.0 { value } else { 0.0 }
                };
                [unmatte(c[0], m[0]), unmatte(c[1], m[1]), unmatte(c[2], m[2]), a]
            }
        }
    }
}

/// Convert a FilmCraft frame to an [`Image`].
#[cfg(test)]
pub(crate) fn frame_to_image(f: &VideoFrame, op: AlphaOp) -> Image {
    frame_to_image_in(f, op, Vec::new())
}

/// Convert a FilmCraft frame to an [`Image`], reusing `buf`'s allocation when it is large enough
/// (every pixel is overwritten, so a recycled frame's contents do not matter).
pub(crate) fn frame_to_image_in(f: &VideoFrame, op: AlphaOp, mut buf: Vec<Px>) -> Image {
    let (w, h) = (f.width as usize, f.height as usize);
    if buf.len() != w * h {
        buf = vec![[0.0; 4]; w * h];
    }
    let mut img = Image { width: f.width, height: f.height, data: buf };
    if w == 0 || h == 0 {
        return img;
    }
    match &f.data {
        PixelData::Rgba8(d) => convert_rgba8(&mut img.data, d, w, op, |p| p),
        PixelData::RgbaF32(d) => {
            // linear premultiplied → encoded premultiplied
            img.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let src = &d[y * w * 4..(y + 1) * w * 4];
                for (o, s) in row.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
                    let a = s[3];
                    let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
                    let c = [op.float(s[0] * inv) * a, op.float(s[1] * inv) * a, op.float(s[2] * inv) * a];
                    *o = if op.mode == AlphaMode::Ignore { [c[0], c[1], c[2], 1.0] } else { [c[0], c[1], c[2], a] };
                }
            });
        }
        PixelData::Yuv8 { planes, chroma, alpha } => {
            let yuv = Yuv::new(f.color.matrix, f.color.range, 8);
            let amax = 255.0;
            convert_yuv_direct(
                &mut img.data,
                YuvSource {
                    size: (w, h),
                    chroma: *chroma,
                    planes: [&planes[0][..], &planes[1][..], &planes[2][..]],
                    alpha: alpha.as_deref().map(|a| &a[..]),
                    amax,
                },
                &yuv,
                op,
            );
        }
        PixelData::Yuv16 { planes, chroma, bits, alpha } => {
            let yuv = Yuv::new(f.color.matrix, f.color.range, *bits);
            let amax = ((1u32 << *bits) - 1) as f32;
            convert_yuv_direct(
                &mut img.data,
                YuvSource {
                    size: (w, h),
                    chroma: *chroma,
                    planes: [&planes[0][..], &planes[1][..], &planes[2][..]],
                    alpha: alpha.as_deref().map(|a| &a[..]),
                    amax,
                },
                &yuv,
                op,
            );
        }
    }
    img
}

/// An 8-bit frame as [`frame_to_image_in`] converts it and an 8 bpc render then quantises it
/// ([`effectcraft_raster::quantize_px`]), kept as the 8-bit levels: expanded with
/// [`effectcraft_raster::expand_u8`] it is that quantised image to the bit, in a quarter of
/// the memory. `None` for frames with more than 8 bits (10/12-bit Y'CbCr, float).
pub(crate) fn frame_to_rgba8(f: &VideoFrame, op: AlphaOp) -> Option<Frame8> {
    let (w, h) = (f.width as usize, f.height as usize);
    let mut px = vec![[0u8; 4]; w * h];
    if w > 0 && h > 0 {
        match &f.data {
            PixelData::Rgba8(d) => convert_rgba8(&mut px, d, w, op, quantize_px_u8),
            PixelData::Yuv8 { planes, chroma, alpha } => convert_yuv(
                &mut px,
                YuvSource {
                    size: (w, h),
                    chroma: *chroma,
                    planes: [&planes[0][..], &planes[1][..], &planes[2][..]],
                    alpha: alpha.as_deref().map(|a| &a[..]),
                    amax: 255.0,
                },
                &Yuv::new(f.color.matrix, f.color.range, 8),
                op,
                quantize_px_u8,
            ),
            PixelData::RgbaF32(_) | PixelData::Yuv16 { .. } => return None,
        }
    }
    Some(Frame8 { width: f.width, height: f.height, rgba: px.into_flattened() })
}

/// Straight or premultiplied 8-bit RGBA into `out` (one `O` per pixel, made by `store`).
fn convert_rgba8<O: Send>(out: &mut [O], d: &[u8], w: usize, op: AlphaOp, store: impl Fn(Px) -> O + Sync) {
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let Some(src) = d.get(y * w * 4..(y + 1) * w * 4) else { return };
        for (o, s) in row.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
            *o = store(op.apply([U8[s[0] as usize], U8[s[1] as usize], U8[s[2] as usize]], U8[s[3] as usize]));
        }
    });
}

/// A movie frame turned the way its file says it is shown ([`crate::probe::video_turn`]:
/// clockwise quarter turns; anything else leaves it as decoded).
pub(crate) fn turned(img: Image, turn: image::metadata::Orientation) -> Image {
    use image::metadata::Orientation;
    let (w, h) = (img.width as usize, img.height as usize);
    if img.data.len() != w * h || w == 0 || h == 0 {
        return img;
    }
    // The source pixel shown at (x, y) of the turned picture.
    let (tw, th, from): (usize, usize, fn(usize, usize, usize, usize) -> usize) = match turn {
        Orientation::Rotate90 => (h, w, |x, y, w, h| (h - 1 - x) * w + y),
        Orientation::Rotate180 => (w, h, |x, y, w, h| (h - 1 - y) * w + (w - 1 - x)),
        Orientation::Rotate270 => (h, w, |x, y, w, _| x * w + (w - 1 - y)),
        _ => return img,
    };
    let mut data = vec![[0.0; 4]; tw * th];
    data.par_chunks_mut(tw).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            if let Some(s) = img.data.get(from(x, y, w, h)) {
                *px = *s;
            }
        }
    });
    Image { width: tw as u32, height: th as u32, data }
}

/// A FilmCraft frame for a render that shows it at `w` × `h`, at most half its size each way:
/// what `resample(&frame_to_image(f, op), w, h)` makes, converting a quarter of the pixels.
/// Opaque 4:2:0 Y'CbCr is box-filtered to half size before conversion (each 2×2 block of luma,
/// and the [1 6 1]/8 neighbourhood of its chroma sample: the mean of the upsampled chroma its
/// pixels get), then resampled the rest of the way. Conversion is linear until it clips, so
/// this is the RGB box filter `resample` starts with, except in blocks where some colours clip.
/// `None` for other frames.
pub(crate) fn frame_to_image_scaled(f: &VideoFrame, w: u32, h: u32) -> Option<Image> {
    let (fw, fh) = (f.width as usize, f.height as usize);
    if w == 0 || h == 0 || fw % 2 != 0 || fh % 2 != 0 || (w as usize).saturating_mul(2) > fw || (h as usize).saturating_mul(2) > fh {
        return None;
    }
    let half = match &f.data {
        PixelData::Yuv8 { planes, chroma: Chroma::C420, alpha: None } => {
            half_420(fw, fh, [&planes[0][..], &planes[1][..], &planes[2][..]], &Yuv::new(f.color.matrix, f.color.range, 8))?
        }
        PixelData::Yuv16 { planes, chroma: Chroma::C420, bits, alpha: None } => {
            half_420(fw, fh, [&planes[0][..], &planes[1][..], &planes[2][..]], &Yuv::new(f.color.matrix, f.color.range, *bits))?
        }
        _ => return None,
    };
    Some(if (half.width, half.height) == (w, h) { half } else { effectcraft_raster::resample(&half, w, h) })
}

/// An opaque 4:2:0 frame of even size `w` × `h` converted at half that size (see
/// [`frame_to_image_scaled`]); `None` when the planes are too short.
fn half_420<T: Sample>(w: usize, h: usize, [luma, cb, cr]: [&[T]; 3], k: &Yuv) -> Option<Image> {
    /// Row `r` of a plane `n` samples wide (empty past its end).
    fn row_of<T>(p: &[T], r: usize, n: usize) -> &[T] {
        p.get(r.saturating_mul(n)..(r + 1).saturating_mul(n)).unwrap_or_default()
    }
    let (cw, ch) = (w / 2, h / 2);
    if luma.len() < w.checked_mul(h)? || cb.len() < cw * ch || cr.len() < cw * ch {
        return None;
    }
    let mut img = Image::new(cw as u32, ch as u32);
    img.data.par_chunks_mut(cw).enumerate().for_each_init(
        // Chroma rows with their edge samples repeated on both ends, for the horizontal [1 6 1].
        || (vec![0f32; cw + 2], vec![0f32; cw + 2]),
        |(uc, vc), (cy, row)| {
            // The chroma rows above and below weigh 1/8, as `centred` upsampling averages out.
            let rows = [cy.saturating_sub(1), cy, (cy + 1).min(ch - 1)];
            for (dst, plane) in [(&mut *uc, cb), (&mut *vc, cr)] {
                let [above, at, below] = rows.map(|r| row_of(plane, r, cw));
                for (d, ((a, b), c)) in dst[1..=cw].iter_mut().zip(above.iter().zip(at).zip(below)) {
                    *d = ((a.f() + c.f()) * 0.125 + b.f() * 0.75 - k.c_off) * k.c_scale;
                }
                (dst[0], dst[cw + 1]) = (dst[1], dst[cw]);
            }
            let (top, bottom) = (row_of(luma, 2 * cy, w), row_of(luma, 2 * cy + 1, w));
            let pixels = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0).zip(uc.windows(3).zip(vc.windows(3)));
            for (o, ((a, b), (u, v))) in row.iter_mut().zip(pixels) {
                let (u, v) = ((u[0] + u[2]) * 0.125 + u[1] * 0.75, (v[0] + v[2]) * 0.125 + v[1] * 0.75);
                let yy = ((a[0].f() + a[1].f() + b[0].f() + b[1].f()) * 0.25 - k.y_off) * k.y_scale;
                *o = [(yy + k.cr_r * v).clamp(0.0, 1.0), (yy - k.cr_g * v - k.cb_g * u).clamp(0.0, 1.0), (yy + k.cb_b * u).clamp(0.0, 1.0), 1.0];
            }
        },
    );
    Some(img)
}

/// 0..255 → 0..1.
static U8: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

/// Linear → sRGB-encoded (sign-preserving, unclamped above 1 for float footage).
#[inline]
fn encode(v: f32) -> f32 {
    if v < 0.0 {
        -encode(-v)
    } else if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Integer code values → normalised Y'CbCr and the matrix coefficients.
struct Yuv {
    y_scale: f32,
    y_off: f32,
    c_scale: f32,
    c_off: f32,
    cr_r: f32,
    cr_g: f32,
    cb_g: f32,
    cb_b: f32,
}

impl Yuv {
    fn new(m: Matrix, range: Range, bits: u32) -> Self {
        let s = (1u32 << (bits - 8)) as f32;
        let (y_scale, y_off, c_scale, c_off) = match range {
            Range::Limited => (1.0 / (219.0 * s), 16.0 * s, 1.0 / (224.0 * s), 128.0 * s),
            Range::Full => {
                let max = ((1u32 << bits) - 1) as f32;
                (1.0 / max, 0.0, 1.0 / max, (1u32 << (bits - 1)) as f32)
            }
        };
        let (kr, kb) = m.kr_kb();
        let kg = 1.0 - kr - kb;
        let cr_r = 2.0 * (1.0 - kr);
        let cb_b = 2.0 * (1.0 - kb);
        Self { y_scale, y_off, c_scale, c_off, cr_r, cr_g: cr_r * kr / kg, cb_g: cb_b * kb / kg, cb_b }
    }
}

trait Sample: Copy + Send + Sync {
    fn f(self) -> f32;
}
impl Sample for u8 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32
    }
}
impl Sample for u16 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32
    }
}

/// Centred chroma siting (as ffmpeg's swscale and JPEG): for a subsampled axis, full-resolution
/// sample `i` lies ¼ of a chroma sample from chroma sample `i/2` towards its neighbour on that
/// side. Returns (nearest chroma index, neighbour index); the weights are ¾ and ¼.
#[inline(always)]
fn centred(i: usize, n: usize) -> (usize, usize) {
    let c = (i >> 1).min(n - 1);
    let o = if i & 1 == 0 { c.saturating_sub(1) } else { (c + 1).min(n - 1) };
    (c, o)
}

/// One Y'CbCr picture being converted (shared by [`convert_yuv`] and the reduced
/// conversion, [`frame_to_image_reduced`]).
struct YuvPicture<'a, T> {
    w: usize,
    chroma: Chroma,
    cw: usize,
    ch: usize,
    planes: [&'a [T]; 3],
    alpha: Option<&'a [T]>,
    inv_amax: f32,
    k: &'a Yuv,
    op: AlphaOp,
}

/// Per-thread row buffers of a [`YuvPicture`] conversion.
type YuvScratch = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

impl<'a, T: Sample> YuvPicture<'a, T> {
    #[allow(clippy::too_many_arguments)]
    fn new(w: usize, h: usize, chroma: Chroma, planes: [&'a [T]; 3], alpha: Option<&'a [T]>, amax: f32, k: &'a Yuv, op: AlphaOp) -> Self {
        let (sx, sy) = chroma.shifts();
        Self { w, chroma, cw: w.div_ceil(1 << sx), ch: h.div_ceil(1 << sy), planes, alpha, inv_amax: 1.0 / amax, k, op }
    }

    fn scratch(&self) -> YuvScratch {
        (vec![0f32; self.cw], vec![0f32; self.cw], vec![0f32; self.w], vec![0f32; self.w])
    }

    /// Picture row `y` into `row` (`w` pixels).
    fn row(&self, y: usize, row: &mut [Px], (uc, vc, uf, vf): &mut YuvScratch) {
        let (w, cw, ch, k, planes) = (self.w, self.cw, self.ch, self.k, &self.planes);
        let (sx, sy) = self.chroma.shifts();
        // vertical chroma interpolation into normalised rows (Cb, Cr in −0.5..0.5)
        let (r0, r1, t) = if sy == 1 {
            let (c, o) = centred(y, ch);
            (c, o, 0.25)
        } else {
            (y, y, 0.0)
        };
        for (dst, plane) in [(&mut *uc, planes[1]), (&mut *vc, planes[2])] {
            let a = &plane[r0 * cw..r0 * cw + cw];
            let b = &plane[r1 * cw..r1 * cw + cw];
            for ((d, a), b) in dst.iter_mut().zip(a).zip(b) {
                let v = a.f() * (1.0 - t) + b.f() * t;
                *d = (v - k.c_off) * k.c_scale;
            }
        }
        // horizontal
        if sx == 1 {
            for x in 0..w {
                let (c, o) = centred(x, cw);
                uf[x] = uc[c] * 0.75 + uc[o] * 0.25;
                vf[x] = vc[c] * 0.75 + vc[o] * 0.25;
            }
        } else {
            uf.copy_from_slice(&uc[..w]);
            vf.copy_from_slice(&vc[..w]);
        }
        let yrow = &planes[0][y * w..y * w + w];
        let rgb = |x: usize| {
            let (u, v) = (uf[x], vf[x]);
            let yy = (yrow[x].f() - k.y_off) * k.y_scale;
            [(yy + k.cr_r * v).clamp(0.0, 1.0), (yy - k.cr_g * v - k.cb_g * u).clamp(0.0, 1.0), (yy + k.cb_b * u).clamp(0.0, 1.0)]
        };
        match self.alpha {
            // opaque: every alpha interpretation gives the colour itself
            None => {
                for (x, o) in row.iter_mut().enumerate() {
                    let c = rgb(x);
                    *o = [c[0], c[1], c[2], 1.0];
                }
            }
            Some(al) => {
                let arow = &al[y * w..y * w + w];
                for (x, o) in row.iter_mut().enumerate() {
                    *o = self.op.apply(rgb(x), (arow[x].f() * self.inv_amax).clamp(0.0, 1.0));
                }
            }
        }
    }
}

/// Borrowed YUV planes and the geometry/range needed to interpret their samples.
struct YuvSource<'a, T> {
    size: (usize, usize),
    chroma: Chroma,
    planes: [&'a [T]; 3],
    alpha: Option<&'a [T]>,
    amax: f32,
}

/// Y'CbCr straight into `out` (`Px`), avoiding the intermediate row copy when no conversion is needed.
fn convert_yuv_direct<T: Sample>(out: &mut [Px], source: YuvSource<'_, T>, k: &Yuv, op: AlphaOp) {
    let YuvSource { size: (w, h), chroma, planes, alpha, amax } = source;
    let pic = YuvPicture::new(w, h, chroma, planes, alpha, amax, k, op);
    out.par_chunks_mut(w).enumerate().for_each_init(|| pic.scratch(), |s, (y, row)| pic.row(y, row, s));
}

/// Y'CbCr into `out` (one `O` per pixel, made by `store` from the converted pixel).
fn convert_yuv<T: Sample, O: Send>(out: &mut [O], source: YuvSource<'_, T>, k: &Yuv, op: AlphaOp, store: impl Fn(Px) -> O + Sync) {
    let YuvSource { size: (w, h), chroma, planes, alpha, amax } = source;
    let pic = YuvPicture::new(w, h, chroma, planes, alpha, amax, k, op); // The shared picture
    // upstream's `store` (float pixels, or 8-bit levels) over the picture's rows.
    out.par_chunks_mut(w).enumerate().for_each_init(
        || (pic.scratch(), vec![[0.0f32; 4]; w]),
        |(s, px), (y, row)| {
            pic.row(y, px, s);
            for (o, p) in row.iter_mut().zip(px.iter()) {
                *o = store(*p);
            }
        },
    );
}

/// Frame `f` converted at 1/2 (`level` 1) or 1/4 (`level` 2) of its size, pixel for
/// pixel what `effectcraft_raster::resample` makes of the full-size conversion (Half and
/// Quarter resolution), without the full-size picture: each output row converts the picture
/// rows under it into row buffers and filters them as the resample does (Half: a bilinear tap
/// at the centre of each 2×2 block; Quarter: the 2×2 box pre-filter, then that tap). `None`
/// unless `f` is Y'CbCr with sides divisible by 2^`level`.
pub(crate) fn frame_to_image_reduced(f: &VideoFrame, op: AlphaOp, level: u8, buf: Vec<Px>) -> Option<Image> {
    let n = match level {
        1 => 2usize,
        2 => 4,
        _ => return None,
    };
    let (w, h) = (f.width as usize, f.height as usize);
    if w == 0 || h == 0 || !w.is_multiple_of(n) || !h.is_multiple_of(n) {
        return None;
    }
    match &f.data {
        PixelData::Yuv8 { planes, chroma, alpha } => {
            let yuv = Yuv::new(f.color.matrix, f.color.range, 8);
            let pic = YuvPicture::new(w, h, *chroma, [&planes[0][..], &planes[1][..], &planes[2][..]], alpha.as_deref().map(|a| &a[..]), 255.0, &yuv, op);
            Some(reduce_yuv(&pic, w, h, n, buf))
        }
        PixelData::Yuv16 { planes, chroma, bits, alpha } => {
            let yuv = Yuv::new(f.color.matrix, f.color.range, *bits);
            let amax = ((1u32 << *bits) - 1) as f32;
            let pic = YuvPicture::new(w, h, *chroma, [&planes[0][..], &planes[1][..], &planes[2][..]], alpha.as_deref().map(|a| &a[..]), amax, &yuv, op);
            Some(reduce_yuv(&pic, w, h, n, buf))
        }
        PixelData::Rgba8(_) | PixelData::RgbaF32(_) => None,
    }
}

/// The bilinear tap halfway between four pixels (the resample's operation order), drawn
/// over transparent black as its Normal blend does (a pixel without alpha leaves it untouched).
#[inline(always)]
fn centre_tap(a: Px, b: Px, c: Px, d: Px) -> Px {
    let mut s = [0.0f32; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * 0.5;
        let bot = c[i] + (d[i] - c[i]) * 0.5;
        s[i] = top + (bot - top) * 0.5;
    }
    if s[3] <= 0.0 {
        return [0.0; 4];
    }
    let k = 1.0 - s[3];
    [s[0] + 0.0 * k, s[1] + 0.0 * k, s[2] + 0.0 * k, s[3] + 0.0 * k]
}

/// The 2×2 box average of the raster's halving pre-filter (same summation order).
#[inline(always)]
fn box_half(a: Px, b: Px, c: Px, d: Px) -> Px {
    let mut acc = [0.0f32; 4];
    for p in [a, b, c, d] {
        for i in 0..4 {
            acc[i] += p[i];
        }
    }
    acc.map(|v| v * 0.25)
}

/// [`frame_to_image_reduced`] of `pic` (`w` × `h`, both divisible by `n`, 2 or 4).
/// Computes each `n×n` block in stack/L1 storage without full-width RGBA row buffers while
/// preserving bit-exact IEEE-754 operation order with `YuvPicture::row` + `effectcraft_raster::resample`.
fn reduce_yuv<T: Sample>(pic: &YuvPicture<T>, w: usize, h: usize, n: usize, mut buf: Vec<Px>) -> Image {
    let (ow, oh) = (w / n, h / n);
    if buf.len() != ow * oh {
        buf = vec![[0.0; 4]; ow * oh];
    }
    let mut out = Image { width: ow as u32, height: oh as u32, data: buf };
    let (sx, sy) = pic.chroma.shifts();
    let (cw, ch, k, planes) = (pic.cw, pic.ch, pic.k, &pic.planes);
    let fill_chroma = |y: usize, uc: &mut [f32], vc: &mut [f32]| {
        let (r0, r1, t) = if sy == 1 {
            let (c, o) = centred(y, ch);
            (c, o, 0.25)
        } else {
            (y, y, 0.0)
        };
        for (dst, plane) in [(&mut *uc, planes[1]), (&mut *vc, planes[2])] {
            let a = &plane[r0 * cw..r0 * cw + cw];
            let b = &plane[r1 * cw..r1 * cw + cw];
            for ((d, a), b) in dst.iter_mut().zip(a).zip(b) {
                let v = a.f() * (1.0 - t) + b.f() * t;
                *d = (v - k.c_off) * k.c_scale;
            }
        }
    };
    let pixel = |x: usize, y: usize, uc: &[f32], vc: &[f32]| -> Px {
        let (u, v) = if sx == 1 {
            let (c, o) = centred(x, cw);
            (uc[c] * 0.75 + uc[o] * 0.25, vc[c] * 0.75 + vc[o] * 0.25)
        } else {
            (uc[x], vc[x])
        };
        let yy = (planes[0][y * w + x].f() - k.y_off) * k.y_scale;
        let rgb = [(yy + k.cr_r * v).clamp(0.0, 1.0), (yy - k.cr_g * v - k.cb_g * u).clamp(0.0, 1.0), (yy + k.cb_b * u).clamp(0.0, 1.0)];
        match pic.alpha {
            None => [rgb[0], rgb[1], rgb[2], 1.0],
            Some(al) => pic.op.apply(rgb, (al[y * w + x].f() * pic.inv_amax).clamp(0.0, 1.0)),
        }
    };
    const BAND: usize = 8;
    out.data.par_chunks_mut(ow * BAND).enumerate().for_each(|(band, orows)| {
        let mut uc = vec![0f32; cw * n];
        let mut vc = vec![0f32; cw * n];
        for (j, orow) in orows.chunks_exact_mut(ow).enumerate() {
            let y0 = (band * BAND + j) * n;
            for i in 0..n {
                let off = i * cw;
                fill_chroma(y0 + i, &mut uc[off..off + cw], &mut vc[off..off + cw]);
            }
            if n == 2 {
                let (uc0, uc1) = uc.split_at(cw);
                let (vc0, vc1) = vc.split_at(cw);
                for (ox, o) in orow.iter_mut().enumerate() {
                    let x0 = ox * 2;
                    let a = pixel(x0, y0, uc0, vc0);
                    let b = pixel(x0 + 1, y0, uc0, vc0);
                    let c = pixel(x0, y0 + 1, uc1, vc1);
                    let d = pixel(x0 + 1, y0 + 1, uc1, vc1);
                    *o = centre_tap(a, b, c, d);
                }
            } else {
                for (ox, o) in orow.iter_mut().enumerate() {
                    let x0 = ox * 4;
                    let mut hpx = [[0.0f32; 4]; 4];
                    for (hi, hy) in hpx.iter_mut().enumerate() {
                        let ry = hi & 2;
                        let (uc_a, vc_a) = (&uc[ry * cw..(ry + 1) * cw], &vc[ry * cw..(ry + 1) * cw]);
                        let (uc_b, vc_b) = (&uc[(ry + 1) * cw..(ry + 2) * cw], &vc[(ry + 1) * cw..(ry + 2) * cw]);
                        let hx = (hi & 1) * 2;
                        let py = y0 + ry;
                        let px_x = x0 + hx;
                        *hy = box_half(
                            pixel(px_x, py, uc_a, vc_a),
                            pixel(px_x + 1, py, uc_a, vc_a),
                            pixel(px_x, py + 1, uc_b, vc_b),
                            pixel(px_x + 1, py + 1, uc_b, vc_b),
                        );
                    }
                    *o = centre_tap(hpx[0], hpx[1], hpx[2], hpx[3]);
                }
            }
        }
    });
    out
}

/// Convert a still decoded by the `image` crate. Float images (OpenEXR, float TIFF) hold linear
/// light and are sRGB-encoded here (values above 1 are kept), unless the footage preserves RGB.
pub(crate) fn dynamic_to_image(img: &image::DynamicImage, op: AlphaOp) -> Image {
    use image::DynamicImage as D;
    let (w, h) = (img.width(), img.height());
    if let D::ImageRgb32F(_) | D::ImageRgba32F(_) = img {
        let px = img.to_rgba32f();
        let raw = px.as_raw();
        return float_to_image(w, h, op, |i| {
            let s = &raw[i * 4..i * 4 + 4];
            [s[0], s[1], s[2], s[3]]
        });
    }
    let mut out = Image::new(w, h);
    let wu = w as usize;
    if wu == 0 || h == 0 {
        return out;
    }
    match img {
        D::ImageLuma16(_) | D::ImageLumaA16(_) | D::ImageRgb16(_) | D::ImageRgba16(_) => {
            let px = img.to_rgba16();
            let raw = px.as_raw();
            let k = 1.0 / 65535.0;
            out.data.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let s = &raw[(y * wu + x) * 4..(y * wu + x) * 4 + 4];
                    *o = op.apply([s[0] as f32 * k, s[1] as f32 * k, s[2] as f32 * k], s[3] as f32 * k);
                }
            });
        }
        _ => {
            let px = img.to_rgba8();
            let raw = px.as_raw();
            out.data.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let s = &raw[(y * wu + x) * 4..(y * wu + x) * 4 + 4];
                    *o = op.apply([U8[s[0] as usize], U8[s[1] as usize], U8[s[2] as usize]], U8[s[3] as usize]);
                }
            });
        }
    }
    out
}

/// Float RGBA (linear light, alpha straight or premultiplied as the footage says), `px(i)` for
/// pixel `i` in rows, to an [`Image`]: how [`dynamic_to_image`] converts float stills, also used
/// for OpenEXR pictures made from decoded channel planes without an interleaved copy.
pub(crate) fn float_to_image(w: u32, h: u32, op: AlphaOp, px: impl Fn(usize) -> [f32; 4] + Sync) -> Image {
    let mut out = Image::new(w, h);
    let wu = w as usize;
    if wu == 0 || h == 0 {
        return out;
    }
    let premul = op.mode == AlphaMode::Premultiplied;
    out.data.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let s = px(y * wu + x);
            let a = s[3];
            let c = if premul {
                let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
                [op.float(s[0] * inv) * a, op.float(s[1] * inv) * a, op.float(s[2] * inv) * a]
            } else {
                [op.float(s[0]), op.float(s[1]), op.float(s[2])]
            };
            *o = op.apply(c, a.clamp(0.0, 1.0));
        }
    });
    out
}

/// Straight RGBA `f32` pixels (layered stills: Photoshop) to an [`Image`], converted in place: a
/// 2^28-pixel composite is 4 GiB, and a copy beside it was 4 GiB more. Pixels that don't
/// fill `w`×`h` are an error.
pub(crate) fn straight_into_image(w: u32, h: u32, mut px: Vec<[f32; 4]>, op: AlphaOp) -> Option<Image> {
    if (w as usize).checked_mul(h as usize) != Some(px.len()) {
        return None;
    }
    px.par_iter_mut().for_each(|s| *s = op.apply([s[0], s[1], s[2]], s[3].clamp(0.0, 1.0)));
    Some(Image { width: w, height: h, data: px })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Photoshop pixels become the image in place (premultiplied), and pixels that don't
    /// fill the size are refused (the copy indexed past their end and panicked).
    #[test]
    fn photoshop_pixels_convert_in_place_and_a_short_buffer_is_refused() {
        let op = AlphaOp::new(AlphaMode::Straight, [0.0; 3]);
        let px = vec![[1.0, 0.5, 0.0, 0.5], [0.2, 0.2, 0.2, 2.0]];
        let at = px.as_ptr();
        let img = straight_into_image(2, 1, px, op).unwrap();
        assert_eq!(img.data.as_ptr(), at, "no second buffer");
        assert_eq!(img.data, vec![[0.5, 0.25, 0.0, 0.5], [0.2, 0.2, 0.2, 1.0]]);
        assert!(straight_into_image(2, 2, vec![[0.0; 4]; 3], op).is_none());
        assert!(straight_into_image(u32::MAX, u32::MAX, vec![], op).is_none());
    }

    fn yuv_frame(y: u8, u: u8, v: u8, color: filmcraft_color::ColorInfo) -> VideoFrame {
        VideoFrame {
            width: 4,
            height: 2,
            data: PixelData::Yuv8 { planes: [Arc::new(vec![y; 8]), Arc::new(vec![u; 2]), Arc::new(vec![v; 2])], chroma: Chroma::C420, alpha: None },
            color,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        }
    }

    #[test]
    fn limited_range_grey_and_white() {
        let op = AlphaOp::new(AlphaMode::Straight, [0.0; 3]);
        let img = frame_to_image(&yuv_frame(235, 128, 128, filmcraft_color::ColorInfo::REC709), op);
        assert!(img.data.iter().all(|p| (p[0] - 1.0).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5 && p[3] == 1.0));
        let img = frame_to_image(&yuv_frame(126, 128, 128, filmcraft_color::ColorInfo::REC709), op);
        assert!((img.data[0][0] - 110.0 / 219.0).abs() < 1e-5);
    }

    /// A smooth opaque 4:2:0 frame whose colours never clip.
    fn smooth_420(w: usize, h: usize) -> VideoFrame {
        let plane = |w: usize, h: usize, base: f32, amp: f32, fx: f32, fy: f32| -> Arc<Vec<u8>> {
            Arc::new((0..w * h).map(|i| (base + amp * ((i % w) as f32 * fx + (i / w) as f32 * fy).sin()) as u8).collect())
        };
        VideoFrame {
            width: w as u32,
            height: h as u32,
            data: PixelData::Yuv8 {
                planes: [plane(w, h, 125.0, 45.0, 0.31, 0.17), plane(w / 2, h / 2, 128.0, 10.0, 0.4, -0.3), plane(w / 2, h / 2, 128.0, 10.0, -0.2, 0.5)],
                chroma: Chroma::C420,
                alpha: None,
            },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        }
    }

    #[test]
    fn scaled_conversion_matches_resampling_the_converted_frame() {
        let f = smooth_420(96, 64);
        let full = frame_to_image(&f, AlphaOp::new(AlphaMode::Straight, [0.0; 3]));
        for (w, h) in [(48, 32), (32, 21), (24, 16), (13, 9)] {
            let scaled = frame_to_image_scaled(&f, w, h).expect("4:2:0, at most half size");
            let want = effectcraft_raster::resample(&full, w, h);
            assert_eq!((scaled.width, scaled.height), (w, h));
            let worst = scaled.data.iter().zip(&want.data).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "{w}×{h}: {worst}");
        }
        // More than half the size, odd sizes, other chroma layouts: convert the full frame.
        assert!(frame_to_image_scaled(&f, 49, 32).is_none());
        assert!(frame_to_image_scaled(&smooth_420(95, 64), 40, 30).is_none());
        assert!(frame_to_image_scaled(&yuv_frame(100, 128, 128, filmcraft_color::ColorInfo::REC709), 2, 1).is_some());
        let mut f444 = smooth_420(96, 64);
        if let PixelData::Yuv8 { chroma, .. } = &mut f444.data {
            *chroma = Chroma::C444;
        }
        assert!(frame_to_image_scaled(&f444, 48, 32).is_none());
    }

    #[test]
    fn bt709_red() {
        // 8-bit limited BT.709 red: Y 63, Cb 102, Cr 240
        let op = AlphaOp::new(AlphaMode::Straight, [0.0; 3]);
        let p = frame_to_image(&yuv_frame(63, 102, 240, filmcraft_color::ColorInfo::REC709), op).data[0];
        assert!(p[0] > 0.98 && p[1] < 0.02 && p[2] < 0.02, "{p:?}");
    }

    #[test]
    fn alpha_modes() {
        let c = [0.8, 0.4, 0.2];
        let s = AlphaOp::new(AlphaMode::Straight, [0.0; 3]).apply(c, 0.5);
        assert_eq!(s, [0.4, 0.2, 0.1, 0.5]);
        let p = AlphaOp::new(AlphaMode::Premultiplied, [0.0; 3]).apply([0.4, 0.2, 0.1], 0.5);
        assert_eq!(p, [0.4, 0.2, 0.1, 0.5]);
        // premultiplied against white: c = s·a + 1·(1−a)
        let p = AlphaOp::new(AlphaMode::Premultiplied, [1.0; 3]).apply([0.9, 0.7, 0.6], 0.5);
        assert!((p[0] - 0.4).abs() < 1e-6 && (p[2] - 0.1).abs() < 1e-6);
        let i = AlphaOp::new(AlphaMode::Ignore, [0.0; 3]).apply(c, 0.0);
        assert_eq!(i, [0.8, 0.4, 0.2, 1.0]);
    }

    #[test]
    fn float_stills_are_encoded() {
        let img = image::DynamicImage::ImageRgba32F(image::ImageBuffer::from_raw(1, 1, vec![0.2140, 1.0, 4.0, 1.0]).expect("buf"));
        let p = dynamic_to_image(&img, AlphaOp::new(AlphaMode::Premultiplied, [0.0; 3])).data[0];
        assert!((p[0] - 0.5).abs() < 1e-3 && (p[1] - 1.0).abs() < 1e-5 && p[2] > 1.5, "{p:?}");
    }

    /// A `w`×`h` Y'CbCr frame of pseudo-random samples (`bits` 8, or 10 in 16-bit planes).
    fn noise_frame(w: usize, h: usize, chroma: Chroma, bits: u32, with_alpha: bool, seed: u32) -> VideoFrame {
        let (sx, sy) = chroma.shifts();
        let (cw, ch) = (w.div_ceil(1 << sx), h.div_ceil(1 << sy));
        let max = (1u32 << bits) - 1;
        let noise = |n: usize, k: u32| -> Vec<u32> {
            (0..n).map(|i| effectcraft_raster::hash_noise(i as u32, k, seed).mul_add(max as f32, 0.0) as u32 % (max + 1)).collect()
        };
        let (y, u, v, a) = (noise(w * h, 1), noise(cw * ch, 2), noise(cw * ch, 3), noise(w * h, 4));
        let data = if bits == 8 {
            let p = |v: Vec<u32>| Arc::new(v.into_iter().map(|x| x as u8).collect::<Vec<u8>>());
            PixelData::Yuv8 { planes: [p(y), p(u), p(v)], chroma, alpha: with_alpha.then(|| p(a)) }
        } else {
            let p = |v: Vec<u32>| Arc::new(v.into_iter().map(|x| x as u16).collect::<Vec<u16>>());
            PixelData::Yuv16 { planes: [p(y), p(u), p(v)], chroma, bits, alpha: with_alpha.then(|| p(a)) }
        };
        VideoFrame { width: w as u32, height: h as u32, data, color: filmcraft_color::ColorInfo::REC709, par: (1, 1), pts: filmcraft_time::Tick::ZERO }
    }

    /// The reduced conversion (Half / Quarter decoding) is bit for bit the resample of
    /// the full-size conversion that the renderer made at those resolutions: every chroma
    /// layout, depth and alpha interpretation, including transparent pixels.
    #[test]
    fn reduced_conversion_is_the_resample_of_the_full_one() {
        let ops =
            [AlphaOp::new(AlphaMode::Straight, [0.0; 3]), AlphaOp::new(AlphaMode::Premultiplied, [1.0, 0.5, 0.0]), AlphaOp::new(AlphaMode::Ignore, [0.0; 3])];
        let mut checked = 0;
        for (w, h) in [(8usize, 4usize), (24, 12), (40, 36), (1920, 1080)] {
            for chroma in [Chroma::C420, Chroma::C422, Chroma::C444] {
                for (bits, alpha) in [(8, false), (8, true), (10, true)] {
                    let f = noise_frame(w, h, chroma, bits, alpha, (w * 7 + h) as u32);
                    for op in ops {
                        let full = frame_to_image(&f, op);
                        for level in [1u8, 2] {
                            let n = 1usize << level;
                            let Some(got) = frame_to_image_reduced(&f, op, level, Vec::new()) else {
                                assert!(w % n != 0 || h % n != 0, "{w}x{h} level {level}");
                                continue;
                            };
                            let want = effectcraft_raster::resample(&full, (w / n) as u32, (h / n) as u32);
                            assert_eq!((got.width, got.height), (want.width, want.height));
                            let raw = |i: &Image| i.data.iter().flat_map(|p| p.map(f32::to_bits)).collect::<Vec<u32>>();
                            assert!(raw(&got) == raw(&want), "{w}x{h} {chroma:?} {bits}-bit alpha {alpha} level {level}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 50, "{checked}");
        // Sides not divisible: the caller converts at full size.
        assert!(frame_to_image_reduced(&noise_frame(6, 4, Chroma::C420, 8, false, 1), ops[0], 2, Vec::new()).is_none());
    }

    /// `cargo test -p effectcraft-media --release --lib bench_reduced -- --ignored --nocapture`
    #[test]
    #[ignore = "bench: prints timings, run with --ignored --nocapture"]
    fn bench_reduced_1080p() {
        let f = noise_frame(1920, 1080, Chroma::C420, 8, false, 3);
        let op = AlphaOp::new(AlphaMode::Straight, [0.0; 3]);
        for level in [1u8, 2] {
            let n = 1u32 << level;
            for _ in 0..2 {
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    std::hint::black_box(effectcraft_raster::resample(&frame_to_image(&f, op), 1920 / n, 1080 / n));
                }
                let before = t.elapsed() / 20;
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    std::hint::black_box(frame_to_image_reduced(&f, op, level, Vec::new()));
                }
                eprintln!("level {level}: convert + resample {before:?}, reduced conversion {:?}", t.elapsed() / 20);
            }
        }
    }

    /// The 8-bit levels of a frame expand to the float frame quantised to 8 bpc, bit for bit:
    /// 4:2:0 and 4:4:4 Y'CbCr with and without alpha, and RGBA, under every alpha interpretation.
    #[test]
    fn rgba8_levels_are_the_quantised_float_frame() {
        let (w, h) = (37usize, 18usize);
        let noise = |n: usize, seed: usize| Arc::new((0..n).map(|i| ((i * 7919 + seed * 104_729) % 256) as u8).collect::<Vec<u8>>());
        let frame = |data| VideoFrame {
            width: w as u32,
            height: h as u32,
            data,
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        };
        let yuv = |chroma: Chroma, alpha: bool| {
            let n = w.div_ceil(1 << chroma.shifts().0) * h.div_ceil(1 << chroma.shifts().1);
            frame(PixelData::Yuv8 { planes: [noise(w * h, 1), noise(n, 2), noise(n, 3)], chroma, alpha: alpha.then(|| noise(w * h, 4)) })
        };
        let frames = [yuv(Chroma::C420, false), yuv(Chroma::C420, true), yuv(Chroma::C444, true), frame(PixelData::Rgba8(noise(w * h * 4, 5)))];
        for f in &frames {
            for mode in [AlphaMode::Straight, AlphaMode::Premultiplied, AlphaMode::Ignore] {
                let op = AlphaOp::new(mode, [0.2, 0.5, 0.9]);
                let q8 = frame_to_rgba8(f, op).expect("8-bit");
                let mut want = frame_to_image(f, op);
                for p in &mut want.data {
                    effectcraft_raster::quantize_px(p, 255.0, 1.0 / 255.0);
                }
                assert_eq!((q8.width, q8.height), (want.width, want.height));
                for (got, want) in q8.rgba.as_chunks::<4>().0.iter().zip(&want.data) {
                    assert_eq!(effectcraft_raster::expand_u8(*got).map(f32::to_bits), want.map(f32::to_bits));
                }
            }
        }
        let wide = frame(PixelData::RgbaF32(Arc::new(vec![0.5; w * h * 4])));
        assert!(frame_to_rgba8(&wide, AlphaOp::new(AlphaMode::Straight, [0.0; 3])).is_none());
    }

    /// `cargo test -p effectcraft-media --lib bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_convert_1080p() {
        let (w, h) = (1920usize, 1080usize);
        let f = VideoFrame {
            width: w as u32,
            height: h as u32,
            data: PixelData::Yuv8 {
                planes: [Arc::new((0..w * h).map(|i| (i % 251) as u8).collect()), Arc::new(vec![100; w * h / 4]), Arc::new(vec![150; w * h / 4])],
                chroma: Chroma::C420,
                alpha: None,
            },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        };
        let op = AlphaOp::new(AlphaMode::Straight, [0.0; 3]);
        for _ in 0..3 {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(Image::new(1920, 1080));
            }
            eprintln!("alloc {:?}", t.elapsed() / 20);
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(frame_to_image(&f, op));
            }
            eprintln!("convert {:?}", t.elapsed() / 20);
            let mut keep = Vec::new();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                keep.push(frame_to_image(&f, op));
            }
            eprintln!("convert into fresh memory {:?}", t.elapsed() / 20);
            let t = std::time::Instant::now();
            for _ in 0..20 {
                std::hint::black_box(frame_to_image_scaled(&f, 640, 360));
            }
            eprintln!("convert at a third {:?}", t.elapsed() / 20);
        }
    }
}
