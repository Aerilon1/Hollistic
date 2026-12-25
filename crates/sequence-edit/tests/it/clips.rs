use effectcraft_project::{Comp, ItemId, ItemKind};
use effectcraft_sequence_edit::{EditError, bad, expand_links, gap_at, lanes, link_of, merge, next_on_track, subtract, unique_name, with_seq};
use effectcraft_time::Tick;

use crate::{fixture, secs};

fn span(a: f64, b: f64) -> (Tick, Tick) {
    (secs(a), secs(b))
}

#[test]
fn merge_joins_overlaps_and_drops_empty_spans() {
    let m = merge(vec![span(5.0, 6.0), span(1.0, 3.0), span(2.0, 4.0), span(7.0, 7.0), span(4.0, 4.5)]);
    assert_eq!(m, vec![span(1.0, 4.5), span(5.0, 6.0)]);
}

#[test]
fn subtract_cuts_holes_out_of_spans() {
    let out = subtract(&[span(0.0, 10.0)], &[span(2.0, 3.0), span(8.0, 12.0)]);
    assert_eq!(out, vec![span(0.0, 2.0), span(3.0, 8.0)]);
    assert_eq!(subtract(&[span(1.0, 2.0)], &[span(0.0, 5.0)]), vec![]);
}

#[test]
fn links_expand_to_every_part_of_a_group() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, Some(7));
    let b = fx.clip(0.0, 4.0, 0, false, Some(7));
    let c = fx.clip(5.0, 6.0, 1, false, None);
    let comp = fx.comp();
    let mut got = expand_links(comp, &[a]);
    got.sort();
    let mut want = vec![a, b];
    want.sort();
    assert_eq!(got, want);
    assert_eq!(expand_links(comp, &[c]), vec![c]);
    assert_eq!(link_of(comp.layer(a).expect("a")), Some(7));
}

#[test]
fn a_joined_clip_occupies_a_video_and_an_audio_lane() {
    let mut fx = fixture();
    let j = fx.clip(0.0, 4.0, 2, true, None);
    let v = fx.clip(0.0, 4.0, 1, false, None);
    assert_eq!(lanes(fx.comp().layer(j).expect("j")), vec![(false, 2), (true, 2)]);
    assert_eq!(lanes(fx.comp().layer(v).expect("v")), vec![(false, 1)]);
}

#[test]
fn the_next_clip_on_a_track_touches_or_overlaps_and_ignores_other_tracks() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    let b = fx.clip(4.0, 8.0, 0, false, None);
    fx.clip(2.0, 6.0, 1, false, None);
    fx.clip(9.0, 10.0, 0, false, None);
    assert_eq!(next_on_track(fx.comp(), a), Some(b));
    assert_eq!(next_on_track(fx.comp(), b), None, "a gap before the next clip");
}

#[test]
fn gap_at_finds_the_gap_around_a_time_and_refuses_inside_a_clip() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    fx.clip(7.0, 9.0, 0, false, None);
    let (s, e, prev) = gap_at(&fx.p, fx.comp(), 0, secs(5.0), "clip.fillGap").expect("a gap");
    assert_eq!((s, e, prev), (secs(4.0), secs(7.0), Some(a)));
    match gap_at(&fx.p, fx.comp(), 0, secs(2.0), "clip.fillGap") {
        Err(EditError::Bad { cmd, .. }) => assert_eq!(cmd, "clip.fillGap"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // With no clip after it the gap runs to the sequence end.
    let end = fx.comp().duration;
    assert_eq!(gap_at(&fx.p, fx.comp(), 0, secs(10.0), "clip.fillGap").map(|g| (g.0, g.1)).ok(), Some((secs(9.0), end)));
    assert_eq!(gap_at(&fx.p, fx.comp(), 1, secs(0.0), "clip.fillGap").map(|g| (g.0, g.1)).ok(), Some((secs(0.0), end)), "an empty track");
    assert!(gap_at(&fx.p, fx.comp(), 0, end, "clip.fillGap").is_err(), "nothing to fill at the sequence end");
}

#[test]
fn with_seq_runs_the_edit_and_reports_a_missing_comp_and_a_refusal() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    let cid = fx.cid;
    let r: Result<f64, EditError> = with_seq(&mut fx.p, cid, true, |_, comp, _| {
        let l = comp.layer_mut(a).expect("a");
        l.out_point = secs(6.0);
        Ok(l.out_point.seconds())
    });
    assert_eq!(r, Ok(6.0));
    assert_eq!(fx.span(a), (0.0, 6.0));
    let r: Result<(), EditError> = with_seq(&mut fx.p, ItemId(9999), true, |_, _, _| Ok(()));
    assert_eq!(r, Err(EditError::NoComp));
    let r: Result<(), EditError> = with_seq(&mut fx.p, cid, true, |_, _, _| Err(bad("x", "no")));
    assert_eq!(r, Err(EditError::Bad { cmd: "x".into(), msg: "no".into() }));
}

#[test]
fn unique_names_count_up_after_a_space_only() {
    let mut fx = fixture();
    assert_eq!(unique_name(&fx.p, "Sequence"), "Sequence 2");
    assert_eq!(unique_name(&fx.p, "Fresh"), "Fresh");
    let c = Comp::new(10, 10, effectcraft_time::FrameRate::FPS_30, secs(1.0));
    fx.p.add_item("Shot 1.5", effectcraft_color::Label::None, None, ItemKind::Comp(std::sync::Arc::new(c)));
    assert_eq!(unique_name(&fx.p, "Shot 1.5"), "Shot 1.5 2");
}
