//! A 16-bit RGBA PNG writer for working-space frames (Content-Aware Fill's
//! output). 8 bits would band the darks of a linear working space.

use effectcraft_raster::Image;

/// `img` as a 16-bit RGBA PNG: straight colour and alpha, each value clamped to 0..1 and
/// rounded to 1/65535. Values above 1 (HDR) still clip: that is out of scope here.
pub(crate) fn rgba16(img: &Image) -> std::result::Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let bytes: Vec<u8> = img.data.iter().flat_map(|p| p.map(|v| ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes())).flatten().collect();
    let mut out = vec![];
    image::codecs::png::PngEncoder::new(&mut out).write_image(&bytes, img.width, img.height, image::ExtendedColorType::Rgba16).map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_writer_round_trips_16_bit_values() {
        let mut img = Image::new(3, 2);
        let vals = [0.0f32, 1.0 / 65535.0, 0.0015, 0.5, 0.731_234, 1.0];
        for (i, p) in img.data.iter_mut().enumerate() {
            *p = [vals[i], vals[(i + 1) % 6], vals[(i + 2) % 6], 1.0];
        }
        // Out-of-range values clamp.
        img.data[0] = [-0.5, 2.0, f32::NAN, 1.0];
        let bytes = rgba16(&img).unwrap();
        let dec = image::load_from_memory(&bytes).unwrap();
        assert!(matches!(dec, image::DynamicImage::ImageRgba16(_)), "decodes as 16-bit RGBA");
        let raw = dec.to_rgba16();
        assert_eq!(raw.dimensions(), (3, 2));
        for (i, p) in img.data.iter().enumerate() {
            let got = &raw.as_raw()[i * 4..i * 4 + 4];
            for c in 0..4 {
                let want = (if p[c].is_nan() { 0.0 } else { p[c].clamp(0.0, 1.0) } * 65535.0).round() as u16;
                assert_eq!(got[c], want, "pixel {i} channel {c}");
            }
        }
    }
}
