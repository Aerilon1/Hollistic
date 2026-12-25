use std::collections::HashSet;

use effectcraft_project::edit_sequence::{Fade, FadeCurve, Transition, TransitionKind};
use effectcraft_sequence_edit::{cuts_transition, inside_transition, relink_tails, resolve, split_at};

use crate::{fixture, secs};

fn fade() -> Fade {
    Fade { len: secs(0.5), curve: FadeCurve::default(), video: true, audio: true }
}

#[test]
fn a_split_makes_a_tail_without_the_heads_fade_in_and_a_head_without_its_fade_out() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 8.0, 0, false, None);
    let cid = fx.cid;
    if let Some(m) = fx.p.comp_mut(cid).and_then(|c| c.layer_mut(a)).and_then(|l| l.clip.as_mut()) {
        m.fade_in = Some(fade());
        m.fade_out = Some(fade());
    }
    let mut next = fx.p.next_id;
    let tails = split_at(fx.p.comp_mut(cid).expect("comp"), &[a], secs(3.0), &mut next);
    assert_eq!(tails.len(), 1);
    assert_eq!(fx.span(a), (0.0, 3.0));
    assert_eq!(fx.span(tails[0]), (3.0, 8.0));
    let head = fx.comp().layer(a).and_then(|l| l.clip.clone()).expect("head");
    let tail = fx.comp().layer(tails[0]).and_then(|l| l.clip.clone()).expect("tail");
    assert!(head.fade_in.is_some() && head.fade_out.is_none());
    assert!(tail.fade_in.is_none() && tail.fade_out.is_some());
    assert!(tails[0] != a);
}

#[test]
fn a_split_outside_a_clip_or_at_its_edge_makes_nothing() {
    let mut fx = fixture();
    let a = fx.clip(2.0, 4.0, 0, false, None);
    let cid = fx.cid;
    let mut next = fx.p.next_id;
    for t in [1.0, 2.0, 4.0, 5.0] {
        assert!(split_at(fx.p.comp_mut(cid).expect("comp"), &[a], secs(t), &mut next).is_empty(), "t = {t}");
    }
    assert_eq!(fx.comp().layers.len(), 1);
}

#[test]
fn tails_of_a_linked_pair_are_linked_among_themselves() {
    let mut fx = fixture();
    let v = fx.clip(0.0, 8.0, 0, false, Some(5));
    let s = fx.clip(0.0, 8.0, 0, false, Some(5));
    let cid = fx.cid;
    let mut next = fx.p.next_id.max(100);
    let tails = split_at(fx.p.comp_mut(cid).expect("comp"), &[v, s], secs(3.0), &mut next);
    relink_tails(fx.p.comp_mut(cid).expect("comp"), &tails, &mut next);
    let link = |id| fx.comp().layer(id).and_then(|l| l.clip.as_ref()?.link);
    assert_eq!(link(tails[0]), link(tails[1]));
    assert!(link(tails[0]).is_some() && link(tails[0]) != link(v), "not linked to the heads");
    assert_eq!(link(v), link(s));
}

#[test]
fn a_mover_overwrites_what_it_lands_on() {
    let mut fx = fixture();
    let under = fx.clip(0.0, 10.0, 0, false, None);
    let gone = fx.clip(4.0, 5.0, 0, false, None);
    let m = fx.clip(3.0, 6.0, 0, false, None);
    let cid = fx.cid;
    let mut next = fx.p.next_id.max(100);
    resolve(fx.p.comp_mut(cid).expect("comp"), &HashSet::from([m]), false, &mut next);
    assert!(fx.comp().layer(gone).is_none(), "a clip covered whole is removed");
    assert_eq!(fx.span(under), (0.0, 3.0), "the head stays");
    assert_eq!(fx.span(m), (3.0, 6.0));
    let tail = fx.comp().layers.iter().find(|l| l.id != under && l.id != m).expect("tail");
    assert_eq!((tail.in_point, tail.out_point), (secs(6.0), secs(10.0)));
}

#[test]
fn a_cut_inside_a_transition_is_detected() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 5.0, 0, false, None);
    let b = fx.clip(4.0, 9.0, 0, false, None);
    let cid = fx.cid;
    if let Some(m) = fx.p.comp_mut(cid).and_then(|c| c.layer_mut(b)).and_then(|l| l.clip.as_mut()) {
        m.transition_in = Some(Transition { kind: TransitionKind::Dissolve, ..Default::default() });
    }
    let comp = fx.comp();
    assert!(inside_transition(comp, &[a], secs(4.5)));
    assert!(inside_transition(comp, &[b], secs(4.0)), "its start counts");
    assert!(!cuts_transition(comp, &[b], secs(4.0), false), "unless asked not to");
    assert!(!inside_transition(comp, &[b], secs(5.0)), "its end doesn't");
    assert!(!inside_transition(comp, &[b], secs(7.0)));
}
