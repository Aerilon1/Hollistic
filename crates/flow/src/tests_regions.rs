//! per-region cadence on synthetic thumb sequences.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::tests_support::texture;

const S: usize = effectcraft_raster::dedup::SIDE;
/// A 1080p source: 28 × 28 tiles of 8 thumb pixels.
const HD: Grid = Grid { cols: 28, rows: 28 };

fn thumb(f: impl Fn(f64, f64) -> f32) -> Vec<u8> {
    let mut t = vec![0u8; S * S];
    for (i, v) in t.iter_mut().enumerate() {
        let (x, y) = ((i % S) as f64 + 0.5, (i / S) as f64 + 0.5);
        *v = (f(x, y).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    t
}

/// The character's square: (left, top) at frame `k` and its side (thumb pixels).
const SIDE_C: f64 = 48.0;
fn character_at(k: usize) -> (f64, f64) {
    // The camera pans 1 px a frame (the scene moves left); the character moves 2 px right on
    // every drawing, on 2's: on screen it stays about where it is.
    (88.0 - k as f64 + 2.0 * (k / 2) as f64, 88.0)
}

/// Frame `k`: a background panning on 1's, with (`character`) a textured square on 2's over it.
fn frame(k: usize, character: bool) -> Vec<u8> {
    let (cx, cy) = character_at(k);
    thumb(|x, y| {
        if character && x >= cx && x < cx + SIDE_C && y >= cy && y < cy + SIDE_C {
            // Its own texture, carried by the camera and moved by its drawings.
            let own = 2.0 * (k / 2) as f64;
            (texture(8.0 * (x - cx - own) + 500.0, 8.0 * (y - cy) + 500.0) - 0.5) * 2.5 + 0.5
        } else {
            texture(x + k as f64, y)
        }
    })
}

fn clip(n: usize, character: bool) -> Vec<Vec<u8>> {
    (0..n).map(|k| frame(k, character)).collect()
}

/// The tiles the character covers in every frame of `n`.
fn character_tiles(n: usize) -> Vec<usize> {
    let tile = S as f64 / HD.cols as f64;
    (0..HD.tiles())
        .filter(|t| {
            let (x0, y0) = ((t % HD.cols) as f64 * tile, (t / HD.cols) as f64 * tile);
            (0..n).all(|k| {
                let (cx, cy) = character_at(k);
                x0 >= cx && x0 + tile <= cx + SIDE_C && y0 >= cy && y0 + tile <= cy + SIDE_C
            })
        })
        .collect()
}

fn regions(frames: &[Vec<u8>], cuts: &[u32], subject: Option<&[f32]>) -> Vec<Region> {
    let refs: Vec<Option<&[u8]>> = frames.iter().map(|f| Some(f.as_slice())).collect();
    let input = RegionInput { frames: &refs, side: S, first: 100, grid: HD, kept: &[], cuts, subject };
    find(&input, &CadenceOpts { keep_extra: true, ..CadenceOpts::default() })
}

/// A pure pan leaves no residual once the camera is compensated; a character drawn on 2's over
/// it leaves one only on its tiles, and only on the frames it changes (every second frame).
#[test]
fn residuals_show_what_the_camera_does_not_explain() {
    let pan = clip(12, false);
    let refs: Vec<&[u8]> = pan.iter().map(Vec::as_slice).collect();
    let d = tile_diffs(&refs, S, HD);
    let worst = d.comp.iter().skip(1).flatten().fold(0.0f32, |a, b| a.max(*b));
    assert!(worst < 1.0, "a pan: {worst}");
    assert!(d.raw.iter().skip(1).all(|row| row.iter().sum::<f32>() / row.len() as f32 > 0.1), "the pan changes the raw thumbs");
    let both = clip(12, true);
    let refs: Vec<&[u8]> = both.iter().map(Vec::as_slice).collect();
    let d = tile_diffs(&refs, S, HD);
    let inside = character_tiles(12);
    assert!(inside.len() >= 9, "{inside:?}");
    for (k, row) in d.comp.iter().enumerate().skip(1) {
        let on = inside.iter().all(|t| row[*t] > CHANGED);
        let off = inside.iter().all(|t| row[*t] < CHANGED);
        if k % 2 == 0 {
            assert!(on, "frame {k}: a new drawing changes the character's tiles");
        } else {
            assert!(off, "frame {k}: the character holds (it only moves with the camera)");
        }
        // Away from the character (two tiles clear of it) nothing changes on its own.
        let tile = S as f64 / HD.cols as f64;
        for (t, v) in row.iter().enumerate() {
            let (x0, y0) = ((t % HD.cols) as f64 * tile, (t / HD.cols) as f64 * tile);
            let far = x0 + tile < 70.0 || x0 > 160.0 || y0 + tile < 70.0 || y0 > 160.0;
            assert!(!far || *v < CHANGED, "frame {k} tile {t}: {v}");
        }
    }
}

/// The pan with the character on 2's splits into two regions with their own drawings (the
/// background every frame, the character every second); a shot without one doesn't split (it
/// plays as Drawings ▸ Auto); the same thumbs always give the same regions.
#[test]
fn a_pan_and_a_character_on_twos_are_two_regions() {
    let frames = clip(24, true);
    let r = regions(&frames, &[], None);
    assert_eq!(r.len(), 2, "{:?}", r.iter().map(|x| &x.kept).collect::<Vec<_>>());
    assert!(r.iter().all(Region::valid));
    assert!(r.iter().all(|x| (x.from, x.to) == (100, 123)));
    let twos: Vec<u32> = (100..124).step_by(2).collect();
    let every: Vec<u32> = (100..124).collect();
    let bg = r.iter().find(|x| x.kept == every).expect("a background on 1's");
    let ch = r.iter().find(|x| x.kept == twos).expect("a character on 2's");
    // Their masks: the character's tiles in the character's (all but its corners, which the
    // one-tile feather halves), the frame's corners in the background's.
    let tiles = character_tiles(24);
    let corner = |t: usize| {
        [(-1i64, -1i64), (1, -1), (-1, 1), (1, 1)]
            .iter()
            .filter(|(dx, dy)| {
                let (c, r) = ((t % HD.cols) as i64 + dx, (t / HD.cols) as i64 + dy);
                !tiles.contains(&((r * HD.cols as i64 + c) as usize))
            })
            .count()
            >= 3
    };
    for t in tiles.iter().copied().filter(|t| !corner(*t)) {
        let (c, row) = ((t % HD.cols) as i64, (t / HD.cols) as i64);
        assert!(ch.mask.inside(c, row) && !bg.mask.inside(c, row), "tile {t}");
    }
    assert!(bg.mask.inside(0, 0) && bg.mask.inside(27, 27));
    assert!(ch.mask.at(0.5, 0.5) > 0.9 && bg.mask.at(0.02, 0.02) > 0.9);
    // The character's mask reaches a tile past its tiles (feathered there); the background gives
    // way to it: no tile weighs in both at full weight, and every tile weighs in one.
    for t in 0..HD.tiles() {
        let (c, w) = (ch.mask.weights[t], bg.mask.weights[t]);
        assert!(u16::from(c) + u16::from(w) >= 200 && (c < 255 || w == 0), "tile {t}: {c} + {w}");
    }
    assert_eq!(regions(&frames, &[], None), r, "deterministic");
    // A still shot, and the pan alone: one region, so none.
    let still: Vec<Vec<u8>> = (0..24).map(|_| frame(0, true)).collect();
    assert!(regions(&still, &[], None).is_empty());
    assert!(regions(&clip(24, false), &[], None).is_empty());
}

/// A cut splits the range: each shot gets its own regions, inside its own frames.
#[test]
fn each_shot_has_its_own_regions() {
    let mut frames = clip(24, true);
    // A second shot from frame 124: the pan alone (no regions there).
    frames.extend((0..16).map(|k| thumb(|x, y| 0.9 - texture(x + 2.0 * k as f64 + 900.0, y + 300.0) * 0.8)));
    let r = regions(&frames, &[124], None);
    assert_eq!(r.len(), 2);
    assert!(r.iter().all(|x| (x.from, x.to) == (100, 123)), "{:?}", r.iter().map(|x| (x.from, x.to)).collect::<Vec<_>>());
}

/// Follow's area is the subject: two regions (the area with the drawings given for it, the rest
/// with its own), whatever the clustering would find.
#[test]
fn a_follow_area_is_one_region_and_the_rest_the_other() {
    let frames = clip(24, true);
    let area: Vec<f32> = (0..HD.tiles()).map(|t| if (t % HD.cols) < 6 { 1.0 } else { 0.0 }).collect();
    let refs: Vec<Option<&[u8]>> = frames.iter().map(|f| Some(f.as_slice())).collect();
    let given: Vec<u32> = (100..124).step_by(3).collect();
    let input = RegionInput { frames: &refs, side: S, first: 100, grid: HD, kept: &given, cuts: &[], subject: Some(&area) };
    let r = find(&input, &CadenceOpts { keep_extra: true, ..CadenceOpts::default() });
    assert_eq!(r.len(), 2);
    assert_eq!(r[0].kept, given, "the area keeps Follow's drawings");
    assert!(r[0].mask.inside(0, 10) && !r[0].mask.inside(20, 10));
    assert!(r[1].mask.inside(20, 10));
}

#[test]
fn masks_and_grids_are_well_formed() {
    assert_eq!(Grid::for_source(1920, 1080), Grid { cols: 28, rows: 28 });
    assert_eq!(Grid::for_source(320, 180), Grid { cols: 10, rows: 6 });
    assert_eq!(Grid::for_source(0, 0), Grid { cols: 1, rows: 1 });
    let m = RegionMask { cols: 2, rows: 1, weights: vec![255, 0] };
    assert!(m.valid());
    assert_eq!(m.at(0.1, 0.5), 1.0);
    assert!((m.at(0.5, 0.5) - 0.5).abs() < 1e-6);
    assert_eq!(m.at(f64::NAN, 0.5), 0.0);
    let bad = RegionMask { cols: 3, rows: 1, weights: vec![1] };
    assert!(!bad.valid() && bad.at(0.5, 0.5) == 0.0);
    assert!(!Region { from: 5, to: 9, mask: m.clone(), kept: vec![4], ..Region::default() }.valid());
    assert!(Region { from: 5, to: 9, mask: m, kept: vec![5, 7], ..Region::default() }.valid());
}

/// A smooth value noise with features of 4 to 16 pixels (the retime bench's background).
fn fine(x: f64, y: f64) -> f32 {
    let hash = |i: i64, j: i64, o: u64| {
        let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
        v ^= v >> 29;
        v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v ^= v >> 32;
        (v % 10_000) as f64 / 10_000.0
    };
    let mut acc = 0.0;
    for (o, period) in [16.0f64, 8.0, 4.0].into_iter().enumerate() {
        let (fx, fy) = (x / period, y / period);
        let (i, j) = (fx.floor(), fy.floor());
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (s(fx - i), s(fy - j));
        let (i, j, o) = (i as i64, j as i64, o as u64);
        let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
        let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
        acc += (a + (b - a) * sy) / 3.0;
    }
    (0.1 + 0.8 * acc) as f32
}

/// A steady pan of fine texture, 2 px a frame of a
/// 448 × 252 source (1 thumb pixel): the camera search finds nothing for every second pair, which
/// left those pairs' whole difference as "changed on its own" and timed the background on 2's.
/// Those pairs borrow a neighbour's camera: no residual anywhere.
#[test]
fn a_pair_without_a_camera_borrows_its_neighbours() {
    let thumbs: Vec<Vec<u8>> = (0..8)
        .map(|k| {
            let mut img = effectcraft_raster::Image::new(448, 252);
            for y in 0..252u32 {
                for x in 0..448u32 {
                    let v = fine(f64::from(x) + 0.5 + 2.0 * f64::from(k), f64::from(y) + 0.5);
                    img.set(x, y, [v, v, v, 1.0]);
                }
            }
            effectcraft_raster::dedup::thumb_u8(&img).luma
        })
        .collect();
    let refs: Vec<&[u8]> = thumbs.iter().map(Vec::as_slice).collect();
    let grid = Grid::for_source(448, 252);
    let d = tile_diffs(&refs, S, grid);
    for k in 1..8 {
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!(mean(&d.raw[k]) > 5.0, "frame {k}: the pan changes the thumbs");
        assert!(mean(&d.comp[k]) < 1.0, "frame {k}: compensated {} (raw {})", mean(&d.comp[k]), mean(&d.raw[k]));
    }
}

/// The camera search itself finds that
/// pan on every pair: one thumb pixel to the left each time (the odd pairs' fine texture aliased
/// on the half-resolution copy the fit was judged on, and their camera was rejected).
#[test]
fn the_camera_search_finds_every_pair_of_a_fine_texture_pan() {
    let thumbs: Vec<Vec<u8>> = (0..8)
        .map(|k| {
            let mut img = effectcraft_raster::Image::new(448, 252);
            for y in 0..252u32 {
                for x in 0..448u32 {
                    let v = fine(f64::from(x) + 0.5 + 2.0 * f64::from(k), f64::from(y) + 0.5);
                    img.set(x, y, [v, v, v, 1.0]);
                }
            }
            effectcraft_raster::dedup::thumb_u8(&img).luma
        })
        .collect();
    for k in 1..8 {
        let cam = crate::global_motion(&plane(&thumbs[k - 1], S), &plane(&thumbs[k], S));
        let Some(cam) = cam else { panic!("pair {k}: no camera") };
        for p in [[20.0, 20.0], [112.0, 112.0], [200.0, 180.0]] {
            let q = cam.apply(p);
            assert!((q[0] - p[0] + 1.0).abs() < 0.1 && (q[1] - p[1]).abs() < 0.1, "pair {k}: {p:?} → {q:?}");
        }
    }
}

/// On the pan with a character on 2's the background moves only with the camera
/// (Camera) and the character is drawn (Drawn, with the shot's camera: the pan, one thumb pixel a
/// frame to the left); a still shot's single region, and Follow's area, are Drawn.
#[test]
fn the_background_follows_the_camera_and_the_character_is_drawn() {
    let frames = clip(24, true);
    let r = regions(&frames, &[], None);
    let bg = r.iter().find(|x| x.kept.len() == 24).expect("a background on 1's");
    let ch = r.iter().find(|x| x.kept.len() == 12).expect("a character on 2's");
    assert_eq!((bg.role, ch.role), (Role::Camera, Role::Drawn));
    assert!(bg.camera.is_empty() && ch.camera.len() == 24 && ch.valid());
    let px = 1.0 / S as f64;
    for k in 0..24u32 {
        let c = ch.camera_at(f64::from(100 + k)).unwrap().apply([0.5, 0.5]);
        assert!((c[0] - (0.5 - f64::from(k) * px)).abs() < 0.2 * px && (c[1] - 0.5).abs() < 0.2 * px, "frame {k}: {c:?}");
    }
    // The held drawing 100 shown at 101.5 is moved 1.5 thumb pixels left: a pixel there was 1.5
    // to the right in the drawing.
    let back = ch.held_map(100, 101.5).unwrap().apply([0.5, 0.5]);
    assert!((back[0] - (0.5 + 1.5 * px)).abs() < 0.2 * px && (back[1] - 0.5).abs() < 0.2 * px, "{back:?}");
    assert!(ch.held_map(99, 101.0).is_none() && bg.held_map(100, 101.0).is_none());
    // Whole frames: the pan alone is Camera, a still shot Drawn.
    let whole = vec![1.0f32; HD.tiles()];
    let role = |frames: &[Vec<u8>]| {
        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        role_of(&tile_diffs(&refs, S, HD), &whole, HD, S, 0, frames.len() - 1)
    };
    assert_eq!(role(&clip(12, false)), Role::Camera);
    let still: Vec<Vec<u8>> = (0..12).map(|_| frame(0, true)).collect();
    assert_eq!(role(&still), Role::Drawn);
    // Follow's area is Drawn whatever it does.
    let area: Vec<f32> = (0..HD.tiles()).map(|t| if (t % HD.cols) < 6 { 1.0 } else { 0.0 }).collect();
    let r = regions(&frames, &[], Some(&area));
    assert_eq!(r.len(), 2);
    assert_eq!(r[0].role, Role::Drawn);
    assert_eq!(r[0].camera.len(), 24);
}

/// A region's camera must have one matrix per frame of its shot, all finite.
#[test]
fn a_regions_camera_is_checked() {
    let m = RegionMask { cols: 1, rows: 1, weights: vec![255] };
    let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let r = |camera: Vec<[f64; 9]>| Region { from: 5, to: 7, mask: m.clone(), kept: vec![5], role: Role::Drawn, camera };
    assert!(r(vec![id; 3]).valid() && r(vec![]).valid());
    assert!(!r(vec![id; 2]).valid());
    let mut nan = id;
    nan[2] = f64::NAN;
    assert!(!r(vec![id, nan, id]).valid());
    // An identity camera holds the drawing where it is.
    let back = r(vec![id; 3]).held_map(5, 6.5).unwrap().apply([0.25, 0.75]);
    assert!((back[0] - 0.25).abs() < 1e-12 && (back[1] - 0.75).abs() < 1e-12);
}
