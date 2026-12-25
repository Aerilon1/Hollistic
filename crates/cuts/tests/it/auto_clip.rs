//! Auto Clip's analysis, its store and the clips a cut splits.

use std::sync::Arc;

use effectcraft_cuts::auto_clip::{Analysis, Key, Method, current, cut_targets, frame_times, put, thumbnail};
use effectcraft_project::edit_sequence::ClipMeta;
use effectcraft_project::{ItemId, LayerId, LayerSource, build};
use effectcraft_time::Tick;

#[test]
fn methods_parse_and_start_at_their_sensitivity() {
    assert_eq!(Method::parse("fast"), Some(Method::Fast));
    assert_eq!(Method::parse("accurate"), Some(Method::Model));
    assert_eq!(Method::parse("x"), None);
    assert_eq!((Method::Fast.name(), Method::Model.name()), ("fast", "model"));
    assert_eq!(Method::Fast.default_sensitivity(), 75.0);
}

#[test]
fn the_analysis_finds_the_frames_that_start_a_shot() {
    let mut scores = vec![0.0f32; 40];
    scores[20] = 0.9;
    let a = Analysis { method: Method::Model, scores, ..Default::default() };
    assert_eq!(a.cuts(75.0), [20]);
    assert!(a.cuts(0.0).is_empty());
}

/// The store is process-wide: this test is the only one that uses comp 9001.
#[test]
fn the_store_keeps_the_latest_analysis_that_is_still_current() {
    let k = Key { comp: ItemId(9001), layer: None, method: Method::Fast, model: None };
    put(k.clone(), Arc::new(Analysis { stamp: 1, ..Default::default() }));
    assert!(current(&k, 1).is_some());
    assert!(current(&k, 2).is_none(), "a changed comp makes it stale");
    put(k.clone(), Arc::new(Analysis { stamp: 2, ..Default::default() }));
    assert!(current(&k, 1).is_none() && current(&k, 2).is_some());
    assert!(thumbnail(9001, None, Method::Fast, 3).is_none());
}

#[test]
fn frame_times_cover_the_layer_or_the_sequence_picture() {
    let (_, mut comp, l, _) = crate::project_with_layer(64, 36, 2.0, false);
    let id = l.id;
    comp.layers.insert(0, l);
    assert_eq!(frame_times(&comp, Some(id)).map(|t| t.len()), Some(20));
    assert_eq!(frame_times(&comp, None).map(|t| t.len()), Some(20));
    assert!(frame_times(&comp, Some(LayerId(u64::MAX))).is_none());
}

#[test]
fn a_locked_half_keeps_its_link_group_whole() {
    let (mut p, mut comp, mut pic, item) = crate::project_with_layer(64, 36, 2.0, true);
    let mut snd = build::layer(&mut p, &comp, "Snd", LayerSource::Footage { item }, (64, 36), None);
    pic.clip = Some(ClipMeta { video: Some(0), link: Some(7), ..Default::default() });
    snd.clip = Some(ClipMeta { audio: Some(0), link: Some(7), ..Default::default() });
    let (pid, sid) = (pic.id, snd.id);
    comp.layers.extend([pic, snd]);
    let t = Tick::from_seconds_f64(1.0);
    let (ids, skipped) = cut_targets(&comp, t, &[], None, false);
    assert_eq!((ids.len(), skipped.len()), (2, 0));
    if let Some(l) = comp.layer_mut(sid) {
        l.switches.locked = true;
    }
    let (ids, skipped) = cut_targets(&comp, t, &[], None, false);
    assert!(ids.is_empty());
    assert_eq!(skipped, [vec![pid, sid]]);
}
