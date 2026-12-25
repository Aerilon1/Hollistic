//! Cut to Active Speaker's edit of the picture track: a camera that starts late
//! covers only where it plays, its pieces keep its sync, it is hidden on its own track, and Project
//! item pictures are listed for `clip.replace`.

use std::collections::HashSet;

use effectcraft_sequence_edit::speaker_cut::{Assign, Pic, assignments, cut_pieces};

use crate::{fixture, secs};

#[test]
fn a_late_camera_covers_only_where_it_plays_and_keeps_its_sync() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 10.0, 0, false, None);
    // Camera B started 4 s late (its clip starts there, in sync).
    let b = fx.clip(4.0, 10.0, 1, false, None);
    let item = fx.av;
    let shots = vec![(secs(0.0), secs(3.0), Some(Pic::Clip(a))), (secs(3.0), secs(8.0), Some(Pic::Clip(b))), (secs(8.0), secs(10.0), Some(Pic::Item(item)))];
    let plan = assignments(fx.comp(), &[a], &shots);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].1, vec![(secs(0.0), secs(4.0), Assign::Keep), (secs(4.0), secs(8.0), Assign::Copy(b)), (secs(8.0), secs(10.0), Assign::Item(item))]);
    let before = fx.comp().clone();
    let cid = fx.cid;
    let mut next = fx.p.next_id;
    let hide: HashSet<_> = [b].into_iter().collect();
    let cut = cut_pieces(fx.p.comp_mut(cid).expect("comp"), &before, &plan, &hide, &mut next);
    assert_eq!(cut.pieces.len(), 3);
    assert_eq!(cut.pieces[0], a, "the first piece is the clip itself");
    let spans: Vec<(f64, f64)> = cut.pieces.iter().map(|id| fx.span(*id)).collect();
    assert_eq!(spans, vec![(0.0, 4.0), (4.0, 8.0), (8.0, 10.0)]);
    let copy = fx.comp().layer(cut.pieces[1]).expect("the copy").clone();
    assert_eq!(copy.start_time, secs(4.0), "camera B's sync");
    assert_eq!(copy.clip.as_ref().and_then(|m| m.video), Some(0), "on the picture track");
    assert!(copy.clip.as_ref().is_some_and(|m| m.audio.is_none()) && !copy.switches.audio && copy.switches.video);
    let uids_b = before.layer(b).map(|l| l.props.uid).expect("b");
    assert_ne!(copy.props.uid, uids_b, "new property uids");
    assert_eq!(cut.items, vec![(item, vec![cut.pieces[2]])]);
    assert!(!fx.comp().layer(b).expect("b").switches.video, "camera B hidden on its own track");
    assert_eq!(fx.span(b), (4.0, 10.0), "and not cut");
}

#[test]
fn same_pictures_merge_and_a_missing_clip_gives_nothing() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 10.0, 0, false, None);
    let shots = vec![(secs(0.0), secs(5.0), Some(Pic::Clip(a))), (secs(5.0), secs(10.0), None)];
    // Both shots keep the clip's own picture: one piece, nothing to split.
    assert_eq!(assignments(fx.comp(), &[a], &shots)[0].1, vec![(secs(0.0), secs(10.0), Assign::Keep)]);
    // A shot list for a clip that isn't there gives nothing.
    assert!(assignments(fx.comp(), &[effectcraft_project::LayerId(999_999)], &shots).is_empty());
}
