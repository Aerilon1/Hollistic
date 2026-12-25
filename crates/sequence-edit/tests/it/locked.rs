use std::collections::HashSet;

use effectcraft_project::edit_sequence::RippleMode;
use effectcraft_project::{Comp, LayerId};
use effectcraft_sequence_edit::{
    EditError, clear_of_locked, insert_hits_locked, insert_refusal, lands_on_locked, left_behind_by, locked_hit, refuse_locked_links, unlocked,
};
use effectcraft_time::Tick;

use crate::{fixture, secs};

/// Moves clip `id` by `d` unless it is locked (what a move does).
fn move_by(id: LayerId) -> impl Fn(&mut Comp, Tick) + Copy {
    move |c, d| {
        if let Some(l) = c.layer_mut(id).filter(|l| !l.switches.locked) {
            l.start_time += d;
            l.in_point += d;
            l.out_point += d;
        }
    }
}

#[test]
fn a_move_onto_a_locked_clip_is_refused_and_a_drag_stops_at_it() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 2.0, 0, false, None);
    let b = fx.clip(5.0, 8.0, 0, false, None);
    fx.lock(b);
    let comp = fx.comp().clone();
    match clear_of_locked(&comp, secs(4.0), false, "clip.move", move_by(a)) {
        Err(EditError::Bad { cmd, msg }) => {
            assert_eq!(cmd, "clip.move");
            assert!(msg.contains("locked clip") && msg.contains("unlock it first"), "{msg}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // A drag step takes what fits: up to the locked clip (3 s), not the 4 s asked.
    assert_eq!(clear_of_locked(&comp, secs(4.0), true, "clip.move", move_by(a)), Ok(secs(3.0)));
    assert_eq!(clear_of_locked(&comp, secs(1.0), false, "clip.move", move_by(a)), Ok(secs(1.0)));
}

#[test]
fn without_a_locked_clip_nothing_is_refused() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 2.0, 0, false, None);
    fx.clip(5.0, 8.0, 0, false, None);
    assert_eq!(clear_of_locked(fx.comp(), secs(4.0), false, "clip.move", move_by(a)), Ok(secs(4.0)));
}

#[test]
fn locked_hit_names_the_clip_an_edit_runs_onto() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 2.0, 0, false, None);
    let b = fx.clip(5.0, 8.0, 0, false, None);
    fx.lock(b);
    let before = fx.comp().clone();
    let mut after = before.clone();
    move_by(a)(&mut after, secs(4.0));
    assert_eq!(locked_hit(&before, &after).map(|h| h.0), Some(fx.name(b)));
    let mut fine = before.clone();
    move_by(a)(&mut fine, secs(1.0));
    assert_eq!(locked_hit(&before, &fine), None);
}

#[test]
fn nothing_edits_while_a_linked_part_is_locked() {
    let mut fx = fixture();
    let a = fx.clip(0.0, 4.0, 0, false, Some(3));
    let b = fx.clip(0.0, 4.0, 0, false, Some(3));
    let free = fx.clip(6.0, 8.0, 1, false, None);
    assert_eq!(refuse_locked_links(fx.comp(), &[a], "clip.trim"), Ok(()));
    fx.lock(b);
    assert!(matches!(refuse_locked_links(fx.comp(), &[a], "clip.trim"), Err(EditError::Bad { msg, .. }) if msg == "a linked clip is locked"));
    assert_eq!(refuse_locked_links(fx.comp(), &[free], "clip.trim"), Ok(()));
}

#[test]
fn a_locked_part_a_move_leaves_behind_is_named() {
    let mut fx = fixture();
    let pic = fx.clip(0.0, 4.0, 0, false, Some(3));
    let snd = fx.clip(0.0, 4.0, 1, false, Some(3));
    fx.lock(snd);
    let before = fx.comp().clone();
    let mut after = before.clone();
    move_by(pic)(&mut after, secs(2.0));
    // With every lock off the sound would have moved too, so the lock leaves it behind.
    let redo = |u: &mut Comp| {
        for id in [pic, snd] {
            move_by(id)(u, secs(2.0));
        }
    };
    assert_eq!(left_behind_by(&before, &after, redo), Some(fx.name(snd)));
    // An edit that moves nothing leaves nothing behind.
    assert_eq!(left_behind_by(&before, &before, |_| {}), None);
    assert!(unlocked(&before).layers.iter().all(|l| !l.switches.locked));
}

#[test]
fn an_insert_onto_a_locked_clip_is_named_and_a_free_one_is_not() {
    let mut fx = fixture();
    fx.clip(0.0, 4.0, 0, false, None);
    let b = fx.clip(6.0, 8.0, 0, false, None);
    fx.lock(b);
    let name = fx.name(b);
    let comp = fx.comp();
    let mine = [(false, 0u16)];
    assert_eq!(insert_hits_locked(comp, RippleMode::Track, &mine, secs(5.0), secs(2.0)), Some(name.clone()), "lands on it");
    assert_eq!(insert_hits_locked(comp, RippleMode::Track, &mine, secs(9.0), secs(1.0)), None, "after it");
    assert_eq!(lands_on_locked(comp, &[(vec![(false, 0)], secs(5.0), secs(7.0))]), Some(name));
    assert_eq!(lands_on_locked(comp, &[(vec![(false, 1)], secs(5.0), secs(7.0))]), None, "another track");
    // The insert refusal only looks when something is locked.
    let mut open = fixture();
    open.clip(0.0, 4.0, 0, false, None);
    assert_eq!(insert_refusal(open.comp(), RippleMode::Track, &mine, secs(1.0), secs(2.0), &HashSet::new(), 100), None);
}
