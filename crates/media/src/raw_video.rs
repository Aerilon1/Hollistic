//! QuickTime uncompressed video (`raw `: 24-bit RGB, 32-bit ARGB), the format the
//! Uncompressed output module writes. FilmCraft has no decoder for it, so an exported
//! Uncompressed movie imported back showed nothing (every frame transparent). Registered with
//! FilmCraft's decoder registry the first time the pool opens a movie.

use filmcraft_codecs::{CodecError, DecodedFrame, VideoDecoder};
use filmcraft_frame::VideoFrame;
use filmcraft_isobmff::SampleEntry;

/// Register the decoder (once per process).
pub(crate) fn register() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| filmcraft_codecs::register_video_decoder(factory));
}

/// The picture layout of a `raw ` video sample entry: (width, height, alpha).
fn layout(e: &SampleEntry) -> Option<(u32, u32, bool)> {
    let v = e.video.as_ref().filter(|_| e.format.0 == *b"raw ")?;
    raw_layout(v.depth, v.width, v.height)
}

/// [`layout`] from a `raw ` entry's depth and size (the probe's header is
/// `craft_media`'s, the decoder factory's `filmcraft_isobmff`'s).
fn raw_layout(depth: u16, width: u16, height: u16) -> Option<(u32, u32, bool)> {
    let alpha = match depth {
        24 => false,
        32 => true,
        _ => return None,
    };
    (width > 0 && height > 0).then_some((u32::from(width), u32::from(height), alpha))
}

fn factory(e: &SampleEntry) -> Option<filmcraft_codecs::Result<Box<dyn VideoDecoder>>> {
    let (w, h, alpha) = layout(e)?;
    Some(Ok(Box::new(RawDecoder { w, h, alpha }) as Box<dyn VideoDecoder>))
}

/// Whether the movie's video track is 32-bit `raw ` (ARGB), from its header: FilmCraft only
/// reports alpha for ProRes 4444, so the probe asks here.
/// Of a parsed header (the probe parses it once).
pub(crate) fn has_alpha_in(file: &craft_media::isobmff::Mp4File) -> bool {
    file.tracks
        .iter()
        .filter(|t| t.kind == craft_media::isobmff::TrackKind::Video)
        .flat_map(|t| t.entries.first())
        .filter(|e| e.format.0 == *b"raw ")
        .filter_map(|e| e.video.as_ref())
        .any(|v| raw_layout(v.depth, v.width, v.height).is_some_and(|l| l.2))
}

struct RawDecoder {
    w: u32,
    h: u32,
    alpha: bool,
}

impl RawDecoder {
    fn rgba(&self, sample: &[u8]) -> filmcraft_codecs::Result<Vec<u8>> {
        let (w, h) = (self.w as usize, self.h as usize);
        let bpp = if self.alpha { 4 } else { 3 };
        // Rows may be padded (QuickTime pads 24-bit rows to an even byte count): the stride is
        // whatever the sample holds per row.
        let stride = sample.len() / h;
        if stride < w * bpp {
            return Err(CodecError::Decode(format!("raw video sample of {} bytes is short for {w}x{h}", sample.len())));
        }
        let mut out = Vec::with_capacity(w * h * 4);
        for row in sample.chunks_exact(stride).take(h) {
            for p in row[..w * bpp].chunks_exact(bpp) {
                if self.alpha {
                    out.extend_from_slice(&[p[1], p[2], p[3], p[0]]);
                } else {
                    out.extend_from_slice(&[p[0], p[1], p[2], 255]);
                }
            }
        }
        Ok(out)
    }
}

impl VideoDecoder for RawDecoder {
    fn decode(&mut self, sample: &[u8], pts: i64) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        let rgba = self.rgba(sample)?;
        Ok(vec![DecodedFrame { pts, frame: VideoFrame::rgba8(self.w, self.h, rgba), draft: false }])
    }
    fn flush(&mut self) -> Vec<DecodedFrame> {
        Vec::new()
    }
    fn reset(&mut self) {}
    fn name(&self) -> &str {
        "QuickTime uncompressed"
    }
    fn intra_only(&self) -> bool {
        true
    }
    fn is_random_access(&self, _sample: &[u8]) -> Option<bool> {
        Some(true)
    }
    fn is_disposable(&self, _sample: &[u8]) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_rgb_rows_and_argb_decode_to_rgba() {
        // 3x2 RGB, rows padded to 10 bytes (as the Uncompressed module writes them).
        let rgb = RawDecoder { w: 3, h: 2, alpha: false };
        let sample = [0, 1, 2, 4, 5, 6, 8, 9, 10, 0, 12, 13, 14, 16, 17, 18, 20, 21, 22, 0];
        assert_eq!(rgb.rgba(&sample).unwrap(), [0, 1, 2, 255, 4, 5, 6, 255, 8, 9, 10, 255, 12, 13, 14, 255, 16, 17, 18, 255, 20, 21, 22, 255]);
        let argb = RawDecoder { w: 1, h: 1, alpha: true };
        assert_eq!(argb.rgba(&[40, 10, 20, 30]).unwrap(), [10, 20, 30, 40]);
        assert!(rgb.rgba(&sample[..10]).is_err(), "a short sample is a decode error");
    }
}
