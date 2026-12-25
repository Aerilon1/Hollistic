//! The image pyramid DIS and the refinement run on: level 0 is the structure image, each next
//! level a Gaussian (σ 1) then a 2 × 2 box reduction of the one before
//! (`track::plane::Plane::{gaussian, downsample}`, odd sizes round up). Level coordinates follow
//! `Plane`: level `l + 1` coordinate = level `l` coordinate / 2.
//!
//! The number of levels is a pure function of the size ([`level_count`]), so two inputs of the
//! same working size always get the same pyramid shape.
//!
//! (the `effects::pyramid` is not reused: it is a 13-tap RGBA bloom pyramid in the `effects`
//! crate, which will depend on this one, and DIS needs multi-channel float planes with
//! gradients.)

use effectcraft_track::Plane;
use rayon::prelude::*;

/// Most levels a pyramid builds.
pub const MAX_LEVELS: usize = 10;

/// One level: the image and its central-difference gradients.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Level {
    pub img: Plane,
    pub gx: Plane,
    pub gy: Plane,
    /// The data weight per pixel (one channel, 0..1; `None`: 1 everywhere): a
    /// layer's matte, so DIS and the refinement solve only that layer's pixels (`crate::layers`).
    pub mask: Option<Plane>,
}

impl Level {
    pub fn new(img: Plane) -> Level {
        let (gx, gy) = img.gradients();
        Level { img, gx, gy, mask: None }
    }
    /// The data weight at pixel `i` (1 without a mask, or one of another size).
    #[inline]
    pub fn data_weight(&self, i: usize) -> f32 {
        match &self.mask {
            Some(m) if m.w == self.img.w && m.h == self.img.h && m.ch == 1 => m.data.get(i).copied().unwrap_or(1.0),
            _ => 1.0,
        }
    }
    pub fn w(&self) -> usize {
        self.img.w
    }
    pub fn h(&self) -> usize {
        self.img.h
    }
}

/// Levels, finest (0) first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pyramid {
    pub levels: Vec<Level>,
}

/// The number of levels for a `w × h` image: the coarsest level's shorter side stays at least
/// `min_side` (one level when the image itself is smaller), at most `max_levels`; 0 for an empty
/// image.
pub fn level_count(w: usize, h: usize, min_side: usize, max_levels: usize) -> usize {
    if w == 0 || h == 0 || max_levels == 0 {
        return 0;
    }
    let (mut cw, mut ch, mut n) = (w, h, 1);
    while n < max_levels {
        let (nw, nh) = (cw.div_ceil(2), ch.div_ceil(2));
        if nw.min(nh) < min_side.max(1) || (nw, nh) == (cw, ch) {
            break;
        }
        (cw, ch, n) = (nw, nh, n + 1);
    }
    n
}

impl Pyramid {
    /// The pyramid of `plane`.
    pub fn build(plane: &Plane, min_side: usize, max_levels: usize) -> Pyramid {
        let n = level_count(plane.w, plane.h, min_side, max_levels);
        if n == 0 || plane.data.len() != plane.w * plane.h * plane.ch {
            return Pyramid::default();
        }
        let mut imgs = vec![plane.clone()];
        while imgs.len() < n {
            let Some(last) = imgs.last() else { break };
            let next = last.gaussian(1.0).downsample();
            imgs.push(next);
        }
        Pyramid { levels: imgs.into_par_iter().map(Level::new).collect() }
    }

    pub fn sizes(&self) -> Vec<(usize, usize)> {
        self.levels.iter().map(|l| (l.w(), l.h())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_sizes() {
        let p = Pyramid::build(&Plane::new(1920, 1080, 1), 32, MAX_LEVELS);
        assert_eq!(p.sizes(), [(1920, 1080), (960, 540), (480, 270), (240, 135), (120, 68), (60, 34)]);
        assert_eq!(level_count(1920, 1080, 32, MAX_LEVELS), 6);
        let odd = Pyramid::build(&Plane::new(101, 37, 2), 8, MAX_LEVELS);
        assert_eq!(odd.sizes(), [(101, 37), (51, 19), (26, 10)]);
        assert_eq!(level_count(101, 37, 8, 2), 2);
        assert_eq!(level_count(20, 10, 32, MAX_LEVELS), 1, "smaller than min_side: one level");
        assert_eq!(level_count(0, 10, 32, MAX_LEVELS), 0);
        assert!(Pyramid::build(&Plane::new(0, 0, 1), 32, MAX_LEVELS).levels.is_empty());
        // A pure function of the size: the same shape for the same working size.
        assert_eq!(level_count(1920, 1080, 32, MAX_LEVELS), level_count(1920, 1080, 32, MAX_LEVELS));
    }

    #[test]
    fn a_constant_image_stays_constant() {
        let mut p = Plane::new(77, 45, 2);
        for (i, v) in p.data.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.25 } else { 0.75 };
        }
        let pyr = Pyramid::build(&p, 4, MAX_LEVELS);
        assert!(pyr.levels.len() >= 4);
        for l in &pyr.levels {
            for (i, v) in l.img.data.iter().enumerate() {
                let want = if i % 2 == 0 { 0.25 } else { 0.75 };
                assert!((v - want).abs() < 1e-6, "{v}");
            }
            assert!(l.gx.data.iter().chain(&l.gy.data).all(|g| g.abs() < 1e-6));
        }
    }
}
