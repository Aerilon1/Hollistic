//! Compact frame-cache entries. The cache keeps what a decode started from (a
//! movie's decoded frame, an image-sequence frame's decoded pixels) instead of the f32 RGBA picture made from
//! it: a 4:2:0 8-bit frame is about a tenth of its picture. A cache hit makes the picture again
//! with the very call the decode made (`turned(frame_to_image_in(..))`, `dynamic_to_image`), so
//! a hit is bit for bit a miss. A small hot set keeps the last pictures made, outside the
//! budget like the recycled buffers, so the frame on screen and the next few aren't converted
//! again while an effect is tweaked or a short stretch replays.

use std::sync::Arc;

use effectcraft_raster::{Image, Px};
use effectcraft_render::disk_cache::Frame8;
use filmcraft_frame::VideoFrame;
use image::metadata::Orientation;

use crate::convert::{AlphaOp, dynamic_to_image, frame_to_image_in, turned};

/// Pictures the hot set keeps (outside the budget, like `MAX_SPARE` recycled buffers).
pub(crate) const HOT: usize = 4;

/// A frame-cache entry.
#[derive(Clone)]
pub(crate) enum Cached {
    /// A movie frame as its decoder gave it, with how `decode` converted it.
    Planes(Arc<Planes>),
    /// An image-sequence frame's decoded 8- or 16-bit pixels (a single still stays a picture:
    /// every frame of its layers reads it).
    Still(Arc<Still>),
    /// The picture itself: everything else (reduced and sized movie frames, layered files, DPX,
    /// OpenEXR, float stills, animations, placeholders, frames a decode-ahead thread decoded).
    Image(Arc<Image>),
    /// upstream's 8-bit levels of a frame (`FootageSource::frame8`), as kept.
    Q8(Arc<Frame8>),
}

/// A decoded movie frame and the conversion `decode` ran on it.
pub(crate) struct Planes {
    pub(crate) frame: Arc<VideoFrame>,
    pub(crate) op: AlphaOp,
    /// The turn the picture was shown with (after `decode`'s own adjustment).
    pub(crate) turn: Orientation,
}

/// A decoded still and the conversion `decode` ran on it.
pub(crate) struct Still {
    pub(crate) img: image::DynamicImage,
    pub(crate) op: AlphaOp,
}

impl Cached {
    /// The bytes the entry counts against the budget.
    pub(crate) fn bytes(&self) -> usize {
        64 + match self {
            Cached::Planes(p) => p.frame.byte_size(),
            Cached::Still(s) => s.img.as_bytes().len(),
            Cached::Image(i) => i.data.len() * std::mem::size_of::<Px>(),
            Cached::Q8(f) => f.rgba.len(),
        }
    }

    /// Is `other` this very entry (the same decode, not an equal one)?
    pub(crate) fn same(&self, other: &Cached) -> bool {
        match (self, other) {
            (Cached::Planes(a), Cached::Planes(b)) => Arc::ptr_eq(a, b),
            (Cached::Still(a), Cached::Still(b)) => Arc::ptr_eq(a, b),
            (Cached::Image(a), Cached::Image(b)) => Arc::ptr_eq(a, b),
            (Cached::Q8(a), Cached::Q8(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// The picture, when the entry is one.
    pub(crate) fn image(&self) -> Option<&Arc<Image>> {
        match self {
            Cached::Image(i) => Some(i),
            _ => None,
        }
    }

    /// The length of the recycled buffer [`Cached::picture`] can use (0: none).
    pub(crate) fn buffer_len(&self) -> usize {
        match self {
            Cached::Planes(p) => p.frame.width as usize * p.frame.height as usize,
            Cached::Still(_) | Cached::Image(_) | Cached::Q8(_) => 0,
        }
    }

    /// The picture: the same call the decode made (a movie frame's into `buf`).
    pub(crate) fn picture(&self, buf: Vec<Px>) -> Arc<Image> {
        match self {
            Cached::Planes(p) => Arc::new(turned(frame_to_image_in(&p.frame, p.op, buf), p.turn)),
            Cached::Still(s) => Arc::new(dynamic_to_image(&s.img, s.op)),
            Cached::Image(i) => i.clone(),
            // (never asked for: a hit on 8-bit levels returns them; their expansion otherwise)
            Cached::Q8(f) => Arc::new(Image {
                width: f.width,
                height: f.height,
                data: f.rgba.as_chunks::<4>().0.iter().map(|p| effectcraft_raster::expand_u8(*p)).collect(),
            }),
        }
    }

    /// A movie frame's entry.
    pub(crate) fn planes(frame: Arc<VideoFrame>, op: AlphaOp, turn: Orientation) -> Self {
        Cached::Planes(Arc::new(Planes { frame, op, turn }))
    }

    /// A still's entry: only 8- and 16-bit pixels (float ones are no smaller than the picture,
    /// and OpenEXR stays a picture), else `None`.
    pub(crate) fn still(img: image::DynamicImage, op: AlphaOp, path: &str) -> Option<Self> {
        use image::DynamicImage as D;
        let small = matches!(
            img,
            D::ImageLuma8(_)
                | D::ImageLumaA8(_)
                | D::ImageRgb8(_)
                | D::ImageRgba8(_)
                | D::ImageLuma16(_)
                | D::ImageLumaA16(_)
                | D::ImageRgb16(_)
                | D::ImageRgba16(_)
        );
        (small && !path.to_ascii_lowercase().ends_with(".exr")).then(|| Cached::Still(Arc::new(Still { img, op })))
    }

    /// What the cache keeps of a decode that made `img` and kept `kept`: the compact entry when
    /// there is one, it is smaller and `compact` is on, else the picture.
    pub(crate) fn entry(kept: Option<Cached>, img: &Arc<Image>, compact: bool) -> Cached {
        let pic = Cached::Image(img.clone());
        match kept {
            Some(k) if compact && k.bytes() < pic.bytes() => k,
            _ => pic,
        }
    }
}

/// The hot set: the last [`HOT`] pictures made from compact entries, most recent last.
pub(crate) struct Hot<K> {
    items: Vec<(K, Arc<Image>)>,
}

impl<K> Default for Hot<K> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<K: PartialEq> Hot<K> {
    /// The picture of `k`, now the most recent.
    pub(crate) fn get(&mut self, k: &K) -> Option<Arc<Image>> {
        let i = self.items.iter().position(|(x, _)| x == k)?;
        let item = self.items.remove(i);
        let img = item.1.clone();
        self.items.push(item);
        Some(img)
    }

    /// The picture of `k`, its place unchanged (a look that keeps playback's frames).
    pub(crate) fn peek(&self, k: &K) -> Option<Arc<Image>> {
        self.items.iter().find(|(x, _)| x == k).map(|(_, i)| i.clone())
    }

    /// Keep `img` as `k`'s picture; returns the pictures let go (the oldest past [`HOT`], or the
    /// one `k` had).
    pub(crate) fn put(&mut self, k: K, img: Arc<Image>) -> Vec<Arc<Image>> {
        let mut gone = self.remove(&k).into_iter().collect::<Vec<_>>();
        self.items.push((k, img));
        while self.items.len() > HOT {
            gone.push(self.items.remove(0).1);
        }
        gone
    }

    /// Let `k`'s picture go.
    pub(crate) fn remove(&mut self, k: &K) -> Option<Arc<Image>> {
        let i = self.items.iter().position(|(x, _)| x == k)?;
        Some(self.items.remove(i).1)
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// The pictures' bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.items.iter().map(|(_, i)| i.data.len() * std::mem::size_of::<Px>()).sum()
    }
}
