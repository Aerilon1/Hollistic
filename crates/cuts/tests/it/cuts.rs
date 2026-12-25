//! The clips Remove Silence measures, the silence envelope store and the filler scan.

use effectcraft_color::Label;
use effectcraft_cuts::cuts::{Source, begin, fill, fillers_for, missing_seconds, sources, with_envelope};
use effectcraft_project::{ItemId, ItemKind};

#[test]
fn only_unlocked_clips_with_sound_are_measured() {
    let (p, mut comp, l, _) = crate::project_with_layer(64, 36, 2.0, true);
    let id = l.id;
    comp.layers.push(l);
    let s = sources(&p, &comp, &[]);
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].layer, id);
    assert!((s[0].span.1 - s[0].span.0 - 2.0).abs() < 1e-6, "{:?}", s[0].span);
    if let Some(l) = comp.layer_mut(id) {
        l.switches.locked = true;
    }
    assert!(sources(&p, &comp, &[]).is_empty());
    if let Some(l) = comp.layer_mut(id) {
        l.switches.locked = false;
        l.switches.audio = false;
    }
    assert!(sources(&p, &comp, &[]).is_empty());
    let (p, mut comp, l, _) = crate::project_with_layer(64, 36, 2.0, false);
    comp.layers.push(l);
    assert!(sources(&p, &comp, &[]).is_empty(), "footage without sound");
}

/// The store is process-wide and keyed by file: this test owns "envelope-store-test.wav".
#[test]
fn the_envelope_store_asks_only_for_what_is_not_measured() {
    let (p, mut comp, l, _) = crate::project_with_layer(64, 36, 2.0, true);
    comp.layers.push(l);
    let mut srcs: Vec<Source> = sources(&p, &comp, &[]);
    srcs[0].footage.path = "envelope-store-test.wav".into();
    let s = &srcs[0];
    assert!((missing_seconds(&srcs) - 2.0).abs() < 1e-6);
    let todo = begin(s);
    assert_eq!(todo.len(), 1);
    assert!(with_envelope(s, |e| e.is_some()), "begin starts the envelope");
    fill(s, 0.0, &vec![0.5f32; 48_000], 48_000);
    assert!(missing_seconds(&srcs) < 2.0 - 0.9, "{}", missing_seconds(&srcs));
}

#[test]
fn a_comp_without_transcripts_has_no_fillers() {
    let (mut p, mut comp, l, _) = crate::project_with_layer(64, 36, 2.0, true);
    comp.layers.push(l);
    let cid = p.add_item("comp", Label::Aqua, None, ItemKind::Comp(std::sync::Arc::new(comp)));
    assert!(fillers_for(&p, cid).is_empty());
    assert!(fillers_for(&p, ItemId(u64::MAX)).is_empty());
}
