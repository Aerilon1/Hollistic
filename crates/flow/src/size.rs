//! The working size flow is computed at.
//!
//! It depends only on the **source** size, never on the buffer a preview renders at: Half and
//! Quarter previews and the export of the same pair compute (and cache) one field, which
//! callers scale to their output with [`FlowField::scaled_to`](crate::FlowField::scaled_to).
//! The long side is min(source long side, [`MAX_WORKING_SIDE`]), the aspect kept, both sides
//! rounded to even.

use effectcraft_raster::{Image, resample};

/// Longest working side.
pub const MAX_WORKING_SIDE: u32 = 1920;

/// The working size for a `src_w × src_h` source.
pub fn working_size(src_w: u32, src_h: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (0, 0);
    }
    let long = src_w.max(src_h) as f64;
    let k = (MAX_WORKING_SIDE as f64 / long).min(1.0);
    let even = |v: u32| (((v as f64 * k) / 2.0).round() as u32 * 2).max(2);
    (even(src_w), even(src_h))
}

/// `img` (a frame of a `src_w × src_h` source at any buffer size) resampled to the working size
/// (`raster::resample`: a box pre-filter when shrinking).
pub fn to_working(img: &Image, src_w: u32, src_h: u32) -> Image {
    let (w, h) = working_size(src_w, src_h);
    if (img.width, img.height) == (w, h) {
        return img.clone();
    }
    resample(img, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FlowField;

    #[test]
    fn working_sizes() {
        assert_eq!(working_size(3840, 2160), (1920, 1080));
        assert_eq!(working_size(1280, 720), (1280, 720));
        assert_eq!(working_size(2160, 3840), (1080, 1920), "portrait");
        assert_eq!(working_size(4096, 1716), (1920, 804));
        assert_eq!(working_size(0, 10), (0, 0));
        let (w, h) = working_size(1281, 721);
        assert!(w % 2 == 0 && h % 2 == 0);
    }

    /// A Half-resolution preview buffer and the Full one of the same source give the same
    /// working frame size (the source decides, not the buffer).
    #[test]
    fn half_and_full_share_the_working_size() {
        let full = Image::filled(3840, 2160, [0.5, 0.5, 0.5, 1.0]);
        let half = Image::filled(1920, 1080, [0.5, 0.5, 0.5, 1.0]);
        let quarter = Image::filled(960, 540, [0.5, 0.5, 0.5, 1.0]);
        let sizes: Vec<(u32, u32)> = [&full, &half, &quarter].iter().map(|i| to_working(i, 3840, 2160)).map(|i| (i.width, i.height)).collect();
        assert_eq!(sizes, [(1920, 1080); 3]);
    }

    #[test]
    fn a_working_field_scaled_up_doubles_its_vectors() {
        let mut f = FlowField::zero(960, 540);
        f.fw.fill([2.0, -1.25]);
        let big = f.scaled_to(1920, 1080);
        assert!(big.fw.iter().all(|v| *v == [4.0, -2.5]));
    }
}
