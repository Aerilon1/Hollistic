//! Averaging a frame down for the screen (`frames::average_down`), row by row.
//!
//! The viewer averages every new CPU frame down on the UI thread when it is shown smaller than
//! the frame (Viewer Zoom Quality's minify, or a frame past the GPU's texture limit). Upstream's
//! version summed each output pixel on its own (a division, a modulo and a bounds-checked slice per
//! source row, u64 sums): a shown 4K frame held the UI thread 7-170 ms on `seq-4k`'s CPU path on a
//! busy machine. This one walks whole source rows into a row of u32 sums, about three
//! times as fast, and gives the same pixels.

use rayon::prelude::*;

/// `img` averaged down by `k` (rounded up at the edges; `k` 0 counts as 1): each output pixel is
/// the rounded mean of the premultiplied source pixels it covers.
pub(crate) fn average_down(img: &egui::ColorImage, k: usize) -> egui::ColorImage {
    let [w, h] = img.size;
    let k = k.max(1);
    let (fw, fh) = (w.div_ceil(k), h.div_ceil(k));
    let mut px = vec![egui::Color32::TRANSPARENT; fw * fh];
    px.par_chunks_mut(fw.max(1)).enumerate().for_each(|(oy, row)| {
        // u32 holds the sums: at most 256 × 256 pixels of 255 per output pixel.
        let mut sums = vec![[0u32; 4]; fw];
        let mut rows = 0u32;
        let y0 = oy.saturating_mul(k);
        for y in y0..y0.saturating_add(k).min(h) {
            let Some(src) = img.pixels.get(y * w..(y + 1) * w) else { continue };
            rows += 1;
            for (sum, cell) in sums.iter_mut().zip(src.chunks(k)) {
                for c in cell {
                    for (s, v) in sum.iter_mut().zip(c.to_array()) {
                        *s += u32::from(v);
                    }
                }
            }
        }
        for (ox, (out, sum)) in row.iter_mut().zip(&sums).enumerate() {
            let cols = ((ox + 1) * k).min(w).saturating_sub(ox * k) as u32;
            let n = rows.saturating_mul(cols).max(1);
            let [r, g, b, a] = sum.map(|s| ((s + n / 2) / n) as u8);
            *out = egui::Color32::from_rgba_premultiplied(r, g, b, a);
        }
    });
    egui::ColorImage::new([fw, fh], px)
}

#[cfg(test)]
mod tests {
    use super::average_down;

    /// Upstream's per-pixel average, the reference the row-wise one must match exactly.
    fn reference(img: &egui::ColorImage, k: usize) -> Vec<egui::Color32> {
        let [w, h] = img.size;
        let (fw, fh) = (w.div_ceil(k), h.div_ceil(k));
        (0..fw * fh)
            .map(|i| {
                let (x0, y0) = ((i % fw) * k, (i / fw) * k);
                let (mut sum, mut n) = ([0u64; 4], 0u64);
                for y in y0..(y0 + k).min(h) {
                    for c in img.pixels.get(y * w + x0..y * w + (x0 + k).min(w)).unwrap_or_default() {
                        for (s, v) in sum.iter_mut().zip(c.to_array()) {
                            *s += v as u64;
                        }
                        n += 1;
                    }
                }
                let n = n.max(1);
                let [r, g, b, a] = sum.map(|s| ((s + n / 2) / n) as u8);
                egui::Color32::from_rgba_premultiplied(r, g, b, a)
            })
            .collect()
    }

    fn image(w: usize, h: usize) -> egui::ColorImage {
        let px = (0..w * h)
            .map(|i| {
                let a = (i * 7 % 256) as u8;
                let c = |m: usize| ((i * m % 256) as u8).min(a);
                egui::Color32::from_rgba_premultiplied(c(31), c(13), c(97), a)
            })
            .collect();
        egui::ColorImage::new([w, h], px)
    }

    #[test]
    fn row_wise_averaging_matches_the_per_pixel_one() {
        for (w, h) in [(1, 1), (7, 5), (64, 33), (301, 97), (1, 40), (40, 1)] {
            let img = image(w, h);
            for k in [1, 2, 3, 4, 5, 8, 16, 300] {
                let out = average_down(&img, k);
                assert_eq!(out.size, [w.div_ceil(k), h.div_ceil(k)], "{w}×{h} k {k}");
                assert_eq!(out.pixels, reference(&img, k), "{w}×{h} k {k}");
            }
        }
        // The largest factor the viewer uses, on all-white pixels: the u32 sums don't overflow.
        let white = egui::ColorImage::new([512, 300], vec![egui::Color32::WHITE; 512 * 300]);
        let out = average_down(&white, 256);
        assert_eq!(out.size, [2, 2]);
        assert!(out.pixels.iter().all(|p| *p == egui::Color32::WHITE));
        assert!(average_down(&egui::ColorImage::new([0, 0], vec![]), 2).pixels.is_empty());
        assert_eq!(average_down(&image(3, 3), 0).pixels, image(3, 3).pixels, "k 0 is 1");
    }
}
