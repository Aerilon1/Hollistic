use effectcraft_project::LayerSource;
use effectcraft_sequence_edit::{hold_refusal, holdable};

use crate::fixture;

#[test]
fn footage_with_a_picture_is_holdable_and_a_solid_is_not() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    assert!(holdable(&fx.p, fx.comp().layer(a).expect("a")));
    let mut l = fx.comp().layer(a).expect("a").clone();
    l.source = LayerSource::Solid { item: fx.video };
    assert!(!holdable(&fx.p, &l));
}

#[test]
fn hold_refusal_says_why_no_clip_can_hold() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, None);
    fx.clip(4.0, 6.0, 0, false, None);
    let free = fx.clip(10.0, 12.0, 1, false, None);
    assert_eq!(hold_refusal(&fx.p, fx.comp(), &[free]), None, "the end of a track has room");
    assert!(hold_refusal(&fx.p, fx.comp(), &[a]).is_some_and(|m| m.contains("no room")), "touching the next clip, ripple off");
    fx.lock(free);
    assert_eq!(hold_refusal(&fx.p, fx.comp(), &[free]).as_deref(), Some("the clip is locked"));
    assert!(hold_refusal(&fx.p, fx.comp(), &[]).is_some_and(|m| m.contains("footage or composition clip")));
}
