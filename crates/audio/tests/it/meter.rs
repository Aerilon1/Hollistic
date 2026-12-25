use effectcraft_audio::meter::{preview_meter, set_preview_meter};
use effectcraft_effects::loudness::Snapshot;

#[test]
fn the_preview_slot_holds_the_last_snapshot_until_it_is_cleared() {
    // One test owns the process-wide slot.
    set_preview_meter(None);
    assert_eq!(preview_meter(), None);
    let snap = Snapshot { integrated: Some(-23.0), true_peak: Some(-3.0), ..Default::default() };
    set_preview_meter(Some(snap));
    assert_eq!(preview_meter(), Some(snap));
    set_preview_meter(None);
    assert_eq!(preview_meter(), None, "a reset clears it");
}
