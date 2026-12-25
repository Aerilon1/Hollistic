//! Small frames for filmstrips ([`crate::FootageSource::thumbnail_at`]): the
//! reduced decode level a thumbnail can be read at, and the frame fitted to its size.

use std::sync::Arc;

use effectcraft_raster::Image;

/// The reduced decode level (0-2, see [`crate::FootageSource::frame_reduced`]) for a thumbnail at
/// most `max_side` large of footage `w` × `h`: the smallest frame whose larger side is still at
/// least `max_side`, among the levels both sides divide by.
pub fn level(w: u32, h: u32, max_side: u32) -> u8 {
    (1..=2u8).rev().find(|&l| w.is_multiple_of(1 << l) && h.is_multiple_of(1 << l) && (w.max(h) >> l) >= max_side.max(1)).unwrap_or(0)
}

/// `img` resampled to fit in `max_side` × `max_side` (aspect kept), or as it is when it fits.
pub fn fit(img: Arc<Image>, max_side: u32) -> Arc<Image> {
    let (w, h) = (img.width.max(1), img.height.max(1));
    let max_side = max_side.max(1);
    if w.max(h) <= max_side {
        return img;
    }
    let s = max_side as f64 / w.max(h) as f64;
    let (tw, th) = (((w as f64 * s).round() as u32).clamp(1, max_side), ((h as f64 * s).round() as u32).clamp(1, max_side));
    Arc::new(effectcraft_raster::resample(&img, tw, th))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::Mutex;

    use effectcraft_project::{Footage, FootageKind, ItemId};
    use effectcraft_time::Tick;

    use super::*;
    use crate::{CancellableFootage, FloatCurve, FootageSource};

    #[test]
    fn the_smallest_level_still_as_large_as_the_thumbnail() {
        assert_eq!(level(1920, 1080, 128), 2, "480 × 270 is enough");
        assert_eq!(level(1920, 1080, 600), 1, "960 × 540");
        assert_eq!(level(1920, 1080, 1200), 0, "only the full frame");
        assert_eq!(level(1922, 1080, 128), 1, "1922 doesn't divide by 4");
        assert_eq!(level(1921, 1080, 16), 0, "odd sides: full frames only");
        assert_eq!(level(64, 36, 0), 2, "a zero size counts as 1");
    }

    #[test]
    fn frames_fit_the_thumbnail_keeping_their_aspect() {
        let big = fit(Arc::new(Image::new(480, 270)), 128);
        assert_eq!((big.width, big.height), (128, 72));
        let tall = fit(Arc::new(Image::new(270, 480)), 128);
        assert_eq!((tall.width, tall.height), (72, 128));
        let small = Arc::new(Image::new(64, 36));
        assert!(Arc::ptr_eq(&fit(small.clone(), 128), &small), "a frame that fits comes back as it is");
        let line = fit(Arc::new(Image::new(4000, 1)), 100);
        assert_eq!((line.width, line.height), (100, 1));
    }

    /// Records each reduced read's level; plain reads are an error.
    #[derive(Default)]
    struct Levels(Mutex<Vec<u8>>);

    impl FootageSource for Levels {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            panic!("thumbnails read reduced frames")
        }
        fn frame_reduced(&self, _: ItemId, f: &Footage, _: Tick, level: u8) -> Option<Arc<Image>> {
            self.0.lock().unwrap().push(level);
            Some(Arc::new(Image::new(f.width >> level, f.height >> level)))
        }
    }

    #[test]
    fn the_default_reads_a_reduced_frame_and_fits_it() {
        let src = Levels::default();
        let f = Footage { kind: FootageKind::Video, has_video: true, width: 1920, height: 1080, ..Default::default() };
        let img = src.thumbnail_at(ItemId(1), &f, Tick::ZERO, 128).unwrap();
        assert_eq!((img.width, img.height), (128, 72));
        assert_eq!(*src.0.lock().unwrap(), [2]);
        // The viewer's wrapper forwards it (and the warm-up, a no-op here).
        let wrapped = CancellableFootage { inner: &src, cancel: Arc::default() };
        assert!(wrapped.thumbnail_at(ItemId(1), &f, Tick::ZERO, 700).is_some());
        wrapped.warm(ItemId(1), &f, Tick::ZERO, 1, FloatCurve::Srgb);
        assert_eq!(*src.0.lock().unwrap(), [2, 1]);
        // A called-off render reads nothing.
        wrapped.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(wrapped.thumbnail_at(ItemId(1), &f, Tick::ZERO, 128).is_none());
        assert_eq!(src.0.lock().unwrap().len(), 2);
    }
}
