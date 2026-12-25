//! The Delaunay triangulation's properties on random and degenerate point sets.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use super::*;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

/// Every triangle is counter-clockwise and no input point lies strictly inside its circumcircle.
fn check_empty_circles(pts: &[[i32; 2]], tris: &[[u32; 3]], what: &str) {
    let p = |i: u32| [i64::from(pts[i as usize][0]), i64::from(pts[i as usize][1])];
    for t in tris {
        assert!(orient(p(t[0]), p(t[1]), p(t[2])) > 0, "{what}: triangle {t:?} isn't counter-clockwise");
        for (i, q) in pts.iter().enumerate() {
            let q = [i64::from(q[0]), i64::from(q[1])];
            assert!(incircle(p(t[0]), p(t[1]), p(t[2]), q) <= 0, "{what}: point {i} {q:?} inside the circumcircle of {t:?}");
        }
    }
}

/// The triangles cover the convex hull: their areas add up to the hull's (shoelace of the hull).
fn hull_area2(pts: &[[i32; 2]]) -> i64 {
    let mut p: Vec<[i64; 2]> = pts.iter().map(|q| [i64::from(q[0]), i64::from(q[1])]).collect();
    p.sort_unstable();
    p.dedup();
    if p.len() < 3 {
        return 0;
    }
    let mut hull: Vec<[i64; 2]> = vec![];
    for pass in 0..2 {
        let start = hull.len();
        let it: Vec<[i64; 2]> = if pass == 0 { p.clone() } else { p.iter().rev().copied().collect() };
        for q in it {
            while hull.len() >= start + 2 && orient(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0 {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    let mut a = 0;
    for i in 0..hull.len() {
        let (u, v) = (hull[i], hull[(i + 1) % hull.len()]);
        a += u[0] * v[1] - v[0] * u[1];
    }
    a.abs()
}

fn check(pts: &[[i32; 2]], what: &str) {
    let tris = triangulate(pts);
    check_empty_circles(pts, &tris, what);
    let p = |i: u32| [i64::from(pts[i as usize][0]), i64::from(pts[i as usize][1])];
    let area: i64 = tris.iter().map(|t| orient(p(t[0]), p(t[1]), p(t[2]))).sum();
    assert_eq!(area, hull_area2(pts), "{what}: the triangles don't tile the hull");
}

#[test]
fn delaunay_empty_circumcircles_on_10000_random_sets() {
    let mut s = 0x1090;
    for set in 0..10_000 {
        let n = 3 + (lcg(&mut s) % 40) as usize;
        let range = [4, 16, 1000][set % 3];
        let pts: Vec<[i32; 2]> = (0..n).map(|_| [(lcg(&mut s) % range) as i32, (lcg(&mut s) % range) as i32]).collect();
        check(&pts, &format!("set {set}"));
    }
}

#[test]
fn delaunay_degenerate_grids_and_collinear_runs() {
    // A full grid (every square cocircular), with the frame's border run and duplicates.
    let mut grid = vec![];
    for y in 0..=12 {
        for x in 0..=17 {
            grid.push([x * 4, y * 4]);
        }
    }
    grid.extend_from_slice(&[[0, 0], [8, 8], [68, 48]]);
    check(&grid, "grid");
    // Only collinear points: nothing.
    assert!(triangulate(&[[0, 0], [1, 1], [2, 2], [5, 5]]).is_empty());
    assert!(triangulate(&[[3, 3], [3, 3], [3, 3]]).is_empty());
    // A collinear run first, then one point off the line.
    let mut run: Vec<[i32; 2]> = (0..30).map(|i| [i * 3, 0]).collect();
    run.push([40, 9]);
    check(&run, "collinear run");
    // A rectangle's border points (collinear sides) and a few inside.
    let mut rect = vec![[0, 0], [64, 0], [0, 40], [64, 40]];
    for i in 1..16 {
        rect.extend_from_slice(&[[i * 4, 0], [i * 4, 40], [0, (i * 5) % 40], [64, (i * 7) % 40]]);
    }
    rect.extend_from_slice(&[[10, 10], [33, 21], [50, 30]]);
    check(&rect, "rectangle");
}

#[test]
fn delaunay_order_is_canonical() {
    let pts = [[0, 0], [10, 0], [0, 10], [10, 10], [5, 4], [2, 7]];
    let tris = triangulate(&pts);
    let mut sorted = tris.clone();
    sorted.sort_unstable();
    assert_eq!(tris, sorted);
    assert!(tris.iter().all(|t| t[0] < t[1] && t[0] < t[2]), "{tris:?}");
    assert_eq!(triangulate(&pts), tris, "the same input gives the same output");
}

#[test]
fn delaunay_neighbours_are_symmetric() {
    let pts = [[0, 0], [10, 0], [0, 10], [10, 10], [5, 4]];
    let tris = triangulate(&pts);
    let (off, list) = neighbours(pts.len(), &tris);
    for a in 0..pts.len() {
        for &b in &list[off[a] as usize..off[a + 1] as usize] {
            let back = &list[off[b as usize] as usize..off[b as usize + 1] as usize];
            assert!(back.contains(&(a as u32)), "{a} → {b} but not back");
        }
    }
    assert_eq!(off[5] - off[4], 4, "the centre point touches all four corners");
}
