//! Segments and overlap-add on synthetic signals.

use super::*;

fn sine(n: usize, hz: f32, rate: f32) -> Vec<f32> {
    (0..n).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate).sin() * 0.7).collect()
}

#[test]
fn identity_model_is_exact() {
    // Short segments so the input spans many, with a ragged last one.
    let grid = Grid::new(1_000, 0.25);
    assert_eq!(grid.stride, 750);
    for n in [1, 999, 1_000, 1_001, 7_777] {
        let x = sine(n, 440.0, 44_100.0);
        let y: Vec<f32> = x.iter().map(|v| -v * 0.5).collect();
        let out = run(&[x.clone(), y.clone()], grid, &mut |seg| Ok(seg.to_vec()), &mut |_, _| Ok(())).unwrap();
        assert_eq!(out.len(), 2);
        for (got, want) in out.iter().zip([&x, &y]) {
            assert_eq!(got.len(), n);
            let err = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err <= 1e-6, "{n}: {err}");
        }
    }
}

#[test]
fn segments_sit_on_an_absolute_grid_of_the_input() {
    let grid = Grid::new(400, 0.25);
    assert_eq!(grid.offsets(0), Vec::<usize>::new());
    assert_eq!(grid.offsets(1), vec![0]);
    assert_eq!(grid.offsets(1_000), vec![0, 300, 600, 900]);
    // The same samples give the same segments: a longer input shares every full segment.
    let x = sine(2_000, 97.0, 8_000.0);
    let (short, long) = (&x[..1_000], &x[..]);
    let mut seen_short = vec![];
    let _ = run(
        &[short.to_vec()],
        grid,
        &mut |s| {
            seen_short.push(s[0].clone());
            Ok(s.to_vec())
        },
        &mut |_, _| Ok(()),
    );
    let mut seen_long = vec![];
    let _ = run(
        &[long.to_vec()],
        grid,
        &mut |s| {
            seen_long.push(s[0].clone());
            Ok(s.to_vec())
        },
        &mut |_, _| Ok(()),
    );
    // Segments 0, 300 and 600 lie inside both inputs.
    assert_eq!(seen_short[..3], seen_long[..3]);
}

#[test]
fn the_transition_is_the_models_triangle() {
    assert_eq!(weights(4), vec![0.5, 1.0, 1.0, 0.5]);
    assert_eq!(weights(5), vec![1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0]);
    let w = weights(343_980);
    assert_eq!(w.len(), 343_980);
    assert!(w.iter().all(|v| *v > 0.0 && *v <= 1.0));
    assert_eq!(w[171_989], 1.0);
}

#[test]
fn padding_reflects_past_the_end() {
    assert_eq!((0..9).map(|i| mirror(i, 4)).collect::<Vec<_>>(), [0, 1, 2, 3, 2, 1, 0, 1, 2]);
    assert_eq!(mirror(-1, 4), 1);
    assert_eq!(mirror(5, 1), 0);
    assert_eq!(cut(&[1.0, 2.0, 3.0], 1, 6), [2.0, 3.0, 2.0, 1.0, 2.0, 3.0]);
    assert_eq!(cut(&[], 0, 2), [0.0, 0.0]);
    assert_eq!(cut(&[5.0], 0, 3), [5.0, 5.0, 5.0]);
}

#[test]
fn progress_counts_segments_and_a_cancel_stops_the_run() {
    let grid = Grid::new(100, 0.5);
    let x = vec![0.25f32; 420];
    let mut seen = vec![];
    run(std::slice::from_ref(&x), grid, &mut |s| Ok(s.to_vec()), &mut |d, t| {
        seen.push((d, t));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, (1..=9).map(|d| (d, 9)).collect::<Vec<_>>());
    let mut calls = 0;
    let r = run(
        &[x],
        grid,
        &mut |s| {
            calls += 1;
            Ok(s.to_vec())
        },
        &mut |d, _| if d == 2 { Err(JobError::Cancelled) } else { Ok(()) },
    );
    assert!(matches!(r, Err(JobError::Cancelled)));
    assert_eq!(calls, 2, "stopped after the segment it was cancelled in");
}

#[test]
fn a_network_answering_short_is_an_error() {
    let grid = Grid::new(100, 0.25);
    let r = run(&[vec![0.0; 300]], grid, &mut |_| Ok(vec![vec![0.0; 10]]), &mut |_, _| Ok(()));
    assert!(matches!(r, Err(JobError::Failed(..))));
}
