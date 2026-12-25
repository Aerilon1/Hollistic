use effectcraft_project::edit_sequence;
use effectcraft_sequence_edit::{level_db, shift_levels};

use crate::fixture;

#[test]
fn levels_shift_within_the_silent_floor_and_24_db() {
    let mut fx = fixture();
    let s = fx.clip(0.0, 4.0, 0, true, None);
    let cid = fx.cid;
    let l = fx.p.comp_mut(cid).and_then(|c| c.layer_mut(s)).expect("sound clip");
    let start = level_db(l);
    assert!(start.is_some(), "a clip with sound has Audio Levels");
    shift_levels(l, 6.0);
    assert_eq!(level_db(l), start.map(|v| v + 6.0));
    shift_levels(l, 100.0);
    assert_eq!(level_db(l), Some(24.0));
    shift_levels(l, -1000.0);
    assert_eq!(level_db(l), Some(edit_sequence::SILENT_DB));
}

#[test]
fn a_clip_without_sound_has_no_levels_to_shift() {
    let mut fx = fixture();
    let v = fx.clip(0.0, 4.0, 0, false, None);
    let l = fx.comp().layer(v).expect("clip");
    let mut copy = l.clone();
    shift_levels(&mut copy, 3.0);
    assert_eq!(level_db(&copy), level_db(l));
}
