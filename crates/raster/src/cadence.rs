//! Animation cadence — the frames that start a drawing of animation drawn on 2's or 3's.
//!
//! Moved here from the engine's `commands/ai_retime.rs` so that Flow Retime's
//! drawings analysis in the renderer and Remove Dead Frames ▸ On twos / threes share it. The
//! input is `d[i]`, how much frame `i` differs from frame `i − 1` (mean absolute luma, 0–255;
//! `d[0]` is unused): [`cadence_kept`] (the footage map), [`kept_with`] (Flow Retime: First
//! Drawing pins the phase, Keep Extra Drawings) and [`anchored`] (a set step counted from each
//! layer's first frame).

/// The steps a cadence is looked for at (on twos, on threes).
pub const CADENCE_STEPS: [u32; 2] = [2, 3];
/// Frames on each side of a frame that decide its cadence phase (half a second at 24 fps).
pub const CADENCE_WINDOW: usize = 12;
/// A stretch has a cadence when its drawing frames change this many times more than the others.
pub const CADENCE_CONTRAST: f32 = 1.6;
/// A frame off the phase that changes at least this fraction of the drawing frames' mean is a
/// drawing too (a cut, a change of phase, a drawing held for one frame).
pub const CADENCE_EXTRA: f32 = 0.6;
/// The smallest change (0–255 luma) a phase's change is compared against (exact holds).
pub const CADENCE_FLOOR: f32 = 0.25;
/// A frame's change counts at most this many times the median change around it.
pub const CADENCE_CAP: f32 = 4.0;
/// Where a set step has no clear cadence, a frame off the phase changing this many times
/// the median change around it is kept (a cut, a flash; not an overlay moving on another
/// cadence, like grass blowing on twos over a character on threes: ~3× the frames between).
pub const CADENCE_CUT: f32 = 4.0;

/// Around frame `i`, the phase (`frame % step`) whose frames change most, how many times more
/// than the other frames they change, their mean change and (custom) the median change.
pub fn cadence_window(d: &[f32], i: usize, step: usize) -> (usize, f32, f32, f32) {
    let lo = i.saturating_sub(CADENCE_WINDOW).max(1);
    let hi = (i + CADENCE_WINDOW + 1).min(d.len());
    // A cut (or a flash) counts no more than CADENCE_CAP times the window's median
    // change, so the frames just after a cut keep their own cadence's phase.
    let mut sorted: Vec<f32> = d.iter().take(hi).skip(lo).copied().collect();
    sorted.sort_by(f32::total_cmp);
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let cap = CADENCE_CAP * median.max(CADENCE_FLOOR);
    let step = step.max(1);
    let (mut sum, mut cnt) = (vec![0.0f32; step], vec![0u32; step]);
    for (j, v) in d.iter().enumerate().take(hi).skip(lo) {
        if let (Some(s), Some(c)) = (sum.get_mut(j % step), cnt.get_mut(j % step)) {
            *s += v.min(cap);
            *c += 1;
        }
    }
    let (total, all) = (sum.iter().sum::<f32>(), cnt.iter().sum::<u32>());
    let mut best = (0, 0.0, 0.0, median);
    for (p, (s, c)) in sum.iter().zip(&cnt).enumerate() {
        if *c == 0 || *c == all {
            continue;
        }
        let on = s / *c as f32;
        let off = (total - s) / (all - c) as f32;
        let contrast = on / off.max(CADENCE_FLOOR);
        if contrast > best.1 {
            best = (p, contrast, on, median);
        }
    }
    best
}

/// The frames that start a drawing of animation drawn on `step`s (`None`: twos or threes,
/// whichever fits better), from `d[i]`, how much frame `i` differs from frame `i − 1` (0–255;
/// `d[0]` is unused). Each frame's phase comes from the frames around it, so it follows cuts and
/// changes of phase; a stretch without a clear cadence (animation on ones, a still) keeps every
/// frame. Returns the kept frames (the first always) and the step.
///
/// Found from the footage, the step is picked around each frame too (a clip can be on
/// twos in one shot and on threes in the next). A step that is set applies everywhere: where the
/// frames around show no clear cadence (a camera move over a still drawing, a background moving
/// on every frame), the phase and the size of a drawing's change come from the nearest frames
/// that do, and only frames changing like a drawing (or a cut) are kept off the phase.
pub fn cadence_kept(d: &[f32], step: Option<u32>) -> (Vec<u32>, u32) {
    decide(d, step, None, true)
}

/// Flow Retime's drawings: [`cadence_kept`] over `d`, the changes of the frames
/// `range.0..=range.1` (`d[0]` is the first frame's, unused), returning those frames' numbers.
///
/// - `first` (First Drawing, a frame number) pins the phase: the frames `first + k·step` inside
///   the range are drawings. With `step` `None` (Auto) the step is the one found.
/// - `keep_extra` (Keep Extra Drawings) keeps the frames off the phase that change like a
///   drawing (a cut, a flash, a drawing held for one frame); off, only the phase's frames (and
///   the range's first frame) are kept. Where no step shows a cadence, Auto keeps every frame
///   either way (animation on ones isn't an "extra").
///
/// With a pinned phase, an off-phase frame is an extra when the pinned phase is the window's
/// clearest one and it changes at least [`CADENCE_EXTRA`] times the phase's mean change; where
/// another phase changes more (particles on the other 2's), only a cut ([`CADENCE_CUT`] times the
/// median change) is.
pub fn kept_with(d: &[f32], step: Option<u32>, first: Option<u32>, keep_extra: bool, range: (u32, u32)) -> (Vec<u32>, u32) {
    let (lo, hi) = (range.0, range.1.max(range.0));
    let n = (hi - lo + 1) as usize;
    let d = d.get(..n.min(d.len())).unwrap_or(d);
    let step = match (step, first) {
        (None, Some(_)) => Some(decide(d, None, None, true).1),
        (s, _) => s,
    };
    let pin = first.zip(step).map(|(f, s)| {
        let s = s.max(2);
        (i64::from(f) - i64::from(lo)).rem_euclid(i64::from(s)) as u32
    });
    let (kept, step) = decide(d, step, pin, keep_extra);
    (kept.into_iter().map(|i| i + lo).collect(), step)
}

/// A run of at least this many frames that don't change is a hold (longer than a
/// drawing on 4's).
pub const HOLD_MIN: usize = 4;

/// Drawings ▸ Per region: [`kept_with`] for each region's changes (`diffs[r][i]`,
/// how much region `r` of frame `range.0 + i` differs from the frame before; `[0]` unused), so
/// each region keeps its own drawings. Holds are pinned: where a region doesn't change for
/// [`HOLD_MIN`] frames or more, the last frame of the hold is a drawing too, so the region holds
/// its drawing until the hold ends instead of moving towards the next drawing through it.
pub fn kept_regions(diffs: &[Vec<f32>], step: Option<u32>, first: Option<u32>, keep_extra: bool, range: (u32, u32)) -> Vec<Vec<u32>> {
    let (lo, hi) = (range.0, range.1.max(range.0));
    let n = (hi - lo + 1) as usize;
    diffs
        .iter()
        .map(|d| {
            let d = d.get(..n.min(d.len())).unwrap_or(d);
            let (mut kept, _) = kept_with(d, step, first, keep_extra, range);
            let mut run = 0usize;
            for i in 1..=d.len() {
                if d.get(i).is_some_and(|v| *v < CADENCE_FLOOR) {
                    run += 1;
                    continue;
                }
                // Frame `i − 1` ends a hold of `run` frames.
                if run >= HOLD_MIN
                    && let Ok(end) = u32::try_from(i - 1)
                {
                    kept.push(lo + end);
                }
                run = 0;
            }
            kept.sort_unstable();
            kept.dedup();
            kept
        })
        .collect()
}

/// The kept frames of `d` and the step reported: `pin` fixes the phase of a set `step`,
/// `keep_extra` keeps the frames off the phase that change like a drawing.
fn decide(d: &[f32], step: Option<u32>, pin: Option<u32>, keep_extra: bool) -> (Vec<u32>, u32) {
    let n = d.len();
    let steps: Vec<usize> = match step {
        Some(s) => vec![s.max(2) as usize],
        None => CADENCE_STEPS.iter().map(|&s| s as usize).collect(),
    };
    // Around each frame: the step that shows the clearest cadence, its phase, contrast and the
    // drawing frames' mean change.
    let around: Vec<(usize, usize, f32, f32, f32)> = (0..n)
        .map(|i| {
            steps
                .iter()
                .map(|&s| {
                    let (p, c, on, med) = cadence_window(d, i, s);
                    (s, p, c, on, med)
                })
                .fold((steps.first().copied().unwrap_or(2), 0, 0.0, 0.0, 0.0), |a, b| if b.2 > a.2 { b } else { a })
        })
        .collect();
    let clear: Vec<usize> = (1..n).filter(|&i| around.get(i).is_some_and(|w| w.2 >= CADENCE_CONTRAST)).collect();
    // The step reported: the one most frames with a clear cadence are on.
    let reported = match step {
        Some(s) => s.max(2) as usize,
        None => steps.iter().copied().max_by_key(|s| clear.iter().filter(|&&i| around.get(i).is_some_and(|w| w.0 == *s)).count()).unwrap_or(2),
    };
    let nearest_clear = |i: usize| {
        let k = clear.partition_point(|&j| j < i);
        let after = clear.get(k).copied();
        let before = k.checked_sub(1).and_then(|k| clear.get(k)).copied();
        match (before, after) {
            (Some(b), Some(a)) => Some(if i - b <= a - i { b } else { a }),
            (b, a) => b.or(a),
        }
    };
    let kept = (0..n)
        .filter(|&i| {
            let (Some(&(s, p, c, on, med)), Some(&di)) = (around.get(i), d.get(i)) else { return false };
            if i == 0 {
                return true;
            }
            // A pinned phase (First Drawing).
            if let Some(ph) = pin {
                if i % s == ph as usize {
                    return true;
                }
                if !keep_extra {
                    return false;
                }
                return if c >= CADENCE_CONTRAST && p == ph as usize { di >= CADENCE_EXTRA * on } else { di >= CADENCE_CUT * med.max(CADENCE_FLOOR) };
            }
            if c >= CADENCE_CONTRAST {
                return i % s == p || (keep_extra && di >= CADENCE_EXTRA * on);
            }
            if step.is_none() {
                return true;
            }
            // A set step without a clear cadence here: the nearest clear frames' phase (its own
            // window's without any); off it, only a cut or a flash (twice the median change).
            let p = nearest_clear(i).and_then(|j| around.get(j)).map_or(p, |w| w.1);
            i % s == p || (keep_extra && di >= CADENCE_CUT * med.max(CADENCE_FLOOR))
        })
        .map(|i| i as u32)
        .collect();
    (kept, reported as u32)
}

/// `kept` with every `step`th frame of each range (first, last), counted from its first
/// frame, and nothing else inside it (a set step there, from where the shot starts) but its last
/// frame: the last drawing holds to the layer's end instead of being blended toward the next
/// shot (the frame after the range, often a cut).
pub fn anchored(kept: &[u32], total: u32, step: u32, ranges: &[(i64, i64)]) -> Vec<u32> {
    let step = i64::from(step.max(1));
    let inside = |i: i64| ranges.iter().any(|(a, b)| (*a..=*b).contains(&i));
    let mut out: Vec<u32> = kept.iter().copied().filter(|i| !inside(i64::from(*i))).collect();
    for (a, b) in ranges {
        let b = (*b).min(i64::from(total) - 1);
        out.extend((*a..=b).step_by(step as usize).chain(std::iter::once(b)).filter(|i| *i >= *a).filter_map(|i| u32::try_from(i).ok()));
    }
    out.sort_unstable();
    out.dedup();
    if out.first() != Some(&0) && total > 0 {
        out.insert(0, 0);
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    /// Frame `i`'s change for animation drawn on `step`s starting at `phase`, with a
    /// background that moves on every frame (`bg`).
    fn drawn(n: usize, step: usize, phase: usize, bg: f32) -> Vec<f32> {
        (0..n).map(|i| if i % step == phase { 30.0 } else { bg }).collect()
    }

    #[test]
    fn cadence_keeps_one_frame_per_drawing() {
        // On twos, drawings on odd frames, the background moving on every frame.
        let (kept, step) = cadence_kept(&drawn(48, 2, 1, 5.0), None);
        assert_eq!(step, 2);
        let mut want = vec![0];
        want.extend((1..48).step_by(2).map(|i| i as u32));
        assert_eq!(kept, want);
        // On threes is found as threes.
        let (kept, step) = cadence_kept(&drawn(48, 3, 2, 3.0), None);
        assert_eq!(step, 3);
        assert!(kept.iter().skip(1).all(|i| i % 3 == 2), "{kept:?}");
        // Exact holds (no background motion) work too.
        assert_eq!(cadence_kept(&drawn(24, 2, 0, 0.0), None).0, (0..24).step_by(2).map(|i| i as u32).collect::<Vec<_>>());
        // Animation on ones keeps every frame.
        let ones: Vec<f32> = (0..48).map(|i| 20.0 + (i % 5) as f32).collect();
        assert_eq!(cadence_kept(&ones, None).0.len(), 48);
    }

    #[test]
    fn cadence_follows_a_change_of_phase() {
        // A cut at frame 48: drawings move from odd to even frames.
        let mut d = drawn(48, 2, 1, 4.0);
        d.extend((48..96).map(|i| if i % 2 == 0 { 30.0 } else { 4.0 }));
        d[48] = 80.0;
        let (kept, _) = cadence_kept(&d, Some(2));
        assert!(kept.iter().filter(|i| (14..40).contains(*i)).all(|i| i % 2 == 1), "{kept:?}");
        assert!(kept.iter().filter(|i| (60..90).contains(*i)).all(|i| i % 2 == 0), "{kept:?}");
        assert!(kept.contains(&48), "the cut's first frame is kept");
    }

    /// A clip on twos in one shot and on threes in the next (the Violet Evergarden
    /// opening: a camera move over a still drawing, a shot on twos, a cut, a shot on threes):
    /// found from the footage, each shot keeps its own drawings. It used to pick one step for the
    /// whole clip, and forcing threes kept every frame of the camera move and the twos.
    #[test]
    fn cadence_finds_twos_and_threes_in_one_clip() {
        let mut d: Vec<f32> = (0..60).map(|i| 0.25 + (i % 4) as f32 * 0.02).collect(); // camera move
        d.extend((60..160).map(|i| if i % 2 == 1 { 1.3 } else { 0.45 })); // on twos, odd frames
        d.push(51.0); // the cut, frame 160
        d.extend((161..240).map(|i| if i % 3 == 0 { 3.5 } else { 0.4 })); // on threes from 162
        let (kept, _) = cadence_kept(&d, None);
        // (Frames within the ±12-frame window of the next shot may take its cadence.)
        assert_eq!(kept.iter().filter(|i| **i < 48).count(), 48, "no cadence: every frame of the camera move");
        assert!(kept.iter().filter(|i| (72..148).contains(*i)).all(|i| i % 2 == 1), "{kept:?}");
        assert_eq!(kept.iter().filter(|i| (72..148).contains(*i)).count(), 38);
        assert!(kept.contains(&160), "the cut's first frame");
        assert!(kept.iter().filter(|i| (172..230).contains(*i)).all(|i| i % 3 == 0), "{kept:?}");
        assert_eq!(kept.iter().filter(|i| (172..230).contains(*i)).count(), 19);
        // Threes set: the camera move goes on threes with the next shot's phase too.
        let mut d3: Vec<f32> = (0..60).map(|i| 0.25 + (i % 4) as f32 * 0.02).collect();
        d3.extend((60..140).map(|i| if i % 3 == 0 { 3.5 } else { 0.4 }));
        let (kept, step) = cadence_kept(&d3, Some(3));
        assert_eq!(step, 3);
        assert!(kept.iter().skip(1).all(|i| i % 3 == 0), "{kept:?}");
        assert_eq!(kept.iter().filter(|i| **i < 60).count(), 20, "{kept:?}");
        // Twos set on a clip without any clear cadence: every second frame, cuts kept.
        let mut flat: Vec<f32> = (0..40).map(|i| 0.3 + (i % 3) as f32 * 0.01).collect();
        flat[21] = 40.0;
        let (kept, _) = cadence_kept(&flat, Some(2));
        assert!(kept.contains(&21), "{kept:?}");
        assert!(kept.len() <= 22, "{kept:?}");
    }

    /// A set step counts from each layer's first frame (the Violet Evergarden opening:
    /// angle 1 from frame 347, angle 2 from the cut at 495, both on threes).
    #[test]
    fn a_set_step_counts_from_each_layers_first_frame() {
        let kept: Vec<u32> = (0..600).collect();
        let a = anchored(&kept, 600, 3, &[(347, 494), (495, 575)]);
        let in_a: Vec<u32> = a.iter().copied().filter(|i| (347..=494).contains(i)).collect();
        assert_eq!(in_a, (347..=494).step_by(3).collect::<Vec<u32>>());
        let in_b: Vec<u32> = a.iter().copied().filter(|i| (495..=575).contains(i)).collect();
        let mut want: Vec<u32> = (495..=575).step_by(3).collect();
        want.push(575); // the last frame: drawing 573 holds to the end, not blended into 576
        assert_eq!(in_b, want);
        assert!(a.contains(&0) && a.contains(&346) && a.contains(&576), "outside the layers: as analysed");
    }

    /// First Drawing pins the phase: the drawings on even frames change most, but
    /// First Drawing 1 says the odd frames are the drawings (the main movement under particles
    /// on the other 2's); Keep Extra Drawings keeps no even frame there (another phase changes
    /// more: only a cut would count).
    #[test]
    fn first_drawing_pins_the_phase() {
        let d = drawn(48, 2, 0, 5.0);
        for keep_extra in [false, true] {
            let (kept, step) = kept_with(&d, Some(2), Some(1), keep_extra, (0, 47));
            assert_eq!(step, 2);
            let mut want = vec![0];
            want.extend((1..48).step_by(2));
            assert_eq!(kept, want, "keep extra {keep_extra}");
        }
        // Auto finds the step (2) and keeps the pinned phase.
        let (kept, step) = kept_with(&d, None, Some(1), false, (0, 47));
        assert_eq!(step, 2);
        assert!(kept.iter().skip(1).all(|i| i % 2 == 1), "{kept:?}");
        // The phase counts in frame numbers: a range from frame 100, First Drawing 7 → odd frames.
        let (kept, _) = kept_with(&d, Some(2), Some(7), false, (100, 147));
        assert_eq!(kept[0], 100, "the range's first frame");
        assert!(kept.iter().skip(1).all(|i| i % 2 == 1), "{kept:?}");
        // Without First Drawing the phase is found: the even frames.
        let (kept, _) = kept_with(&d, Some(2), None, true, (0, 47));
        assert!(kept.iter().all(|i| i % 2 == 0), "{kept:?}");
    }

    /// Keep Extra Drawings off drops the frames kept off the phase (a cut), on keeps
    /// them; on ones (no cadence) Auto keeps every frame either way.
    #[test]
    fn keep_extra_drawings_drops_the_frames_off_the_phase() {
        let mut d = drawn(48, 2, 1, 4.0);
        d[24] = 80.0; // a cut on an even frame
        let (on, _) = kept_with(&d, Some(2), None, true, (0, 47));
        let (off, _) = kept_with(&d, Some(2), None, false, (0, 47));
        assert!(on.contains(&24), "{on:?}");
        assert!(!off.contains(&24), "{off:?}");
        assert!(off.iter().skip(1).all(|i| i % 2 == 1), "{off:?}");
        let ones: Vec<f32> = (0..48).map(|i| 20.0 + (i % 5) as f32).collect();
        assert_eq!(kept_with(&ones, None, None, false, (0, 47)).0.len(), 48);
        // The plain cadence is kept_with over the whole clip with extras.
        assert_eq!(kept_with(&d, None, None, true, (0, 47)), cadence_kept(&d, None));
    }

    /// Per region: a background panning on 1's keeps every frame, a character on
    /// 2's over it every second frame, each from its own changes.
    #[test]
    fn regions_keep_their_own_timing() {
        let bg: Vec<f32> = (0..48).map(|i| 6.0 + (i % 3) as f32 * 0.2).collect();
        let character = drawn(48, 2, 0, 0.1);
        let kept = kept_regions(&[bg.clone(), character.clone()], None, None, true, (100, 147));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0], (100..148).collect::<Vec<u32>>(), "the background: every frame");
        assert_eq!(kept[1], (100..148).step_by(2).collect::<Vec<u32>>(), "the character: on 2's");
        // Each region's list is kept_with's over its own changes.
        assert_eq!(kept[1], kept_with(&character, None, None, true, (100, 147)).0);
        assert!(kept_regions(&[], None, None, true, (0, 9)).is_empty());
    }

    /// A region that holds still for a while keeps the last frame of the hold, so
    /// it doesn't start moving towards its next drawing before the hold ends.
    #[test]
    fn a_held_region_pins_the_end_of_its_hold() {
        // On 2's, then a hold over frames 13..=22 (no change), then on 2's again from 24.
        let mut d = drawn(40, 2, 0, 0.0);
        for v in d.iter_mut().take(23).skip(13) {
            *v = 0.0;
        }
        let kept = kept_regions(&[d.clone()], Some(2), None, false, (0, 39)).remove(0);
        assert!(kept.contains(&22), "the hold's last frame: {kept:?}");
        let plain = kept_with(&d, Some(2), None, false, (0, 39)).0;
        assert!(plain.iter().all(|k| kept.contains(k)), "nothing is dropped");
        // A short pause (a drawing on 2's) pins nothing.
        let twos = kept_regions(&[drawn(24, 2, 0, 0.0)], Some(2), None, false, (0, 23)).remove(0);
        assert_eq!(twos, (0..24).step_by(2).collect::<Vec<u32>>());
    }
}
