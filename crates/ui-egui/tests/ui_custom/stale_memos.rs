//! A memo keyed by an `Arc` never answers for a later `Arc` that took the freed
//! one's address. Each test makes a value, lets it go, makes the next (the allocator hands back
//! the address just freed, often at once), and asks the memo each time: the answer must be the new
//! value's, and a repeat question for the same value must still hit the memo.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::effects::autocutout::Mask;
use effectcraft_ui_egui::panels::cutout_tool::{View, overlay_texture};
use effectcraft_ui_egui::panels::fx_widgets as fw;
use effectcraft_ui_egui::panels::stale_memo;
use effectcraft_ui_egui::panels::waveform_comp::{SigPart, tree_sig};
use serde_json::json;

const TRIES: usize = 1000;

fn frame(v: u8) -> Arc<egui::ColorImage> {
    Arc::new(egui::ColorImage::new([4, 4], vec![egui::Color32::from_rgb(v, 0, 0); 16]))
}

#[test]
fn the_histogram_of_a_freed_frame_is_not_given_for_the_next_one() {
    let _turn = crate::common::turn();
    let ctx = egui::Context::default();
    let mut shown = frame(1);
    let mut h = stale_memo::histogram(&ctx, &shown);
    for i in 0..TRIES {
        drop(shown);
        shown = frame((i % 200) as u8 + 2);
        h = stale_memo::histogram(&ctx, &shown);
        assert_eq!(*h, fw::histogram(&shown), "try {i}: the histogram of an earlier frame");
    }
    assert!(Arc::ptr_eq(&h, &stale_memo::histogram(&ctx, &shown)), "the same frame hits the memo");
}

fn mask(v: u8) -> Arc<Mask> {
    Arc::new(Mask { w: 4, h: 4, matte: vec![v; 16], ..Default::default() })
}

#[test]
fn the_cutout_overlay_of_a_freed_mask_is_not_given_for_the_next_one() {
    let _turn = crate::common::turn();
    let ctx = egui::Context::default();
    let mut m = mask(255);
    let mut tex = overlay_texture(&ctx, "t", 1, View::Red, &[([255, 0, 0], m.clone())]).expect("an overlay");
    for i in 0..TRIES {
        drop(m);
        m = mask(255 - (i % 100) as u8);
        let next = overlay_texture(&ctx, "t", 1, View::Red, &[([255, 0, 0], m.clone())]).expect("an overlay");
        assert_ne!(next.id(), tex.id(), "try {i}: the overlay of an earlier mask");
        let again = overlay_texture(&ctx, "t", 1, View::Red, &[([255, 0, 0], m.clone())]).expect("an overlay");
        assert_eq!(again.id(), next.id(), "the same mask hits the memo");
        tex = next;
    }
}

/// A session with one comp; its tree signature.
fn session_with_comp() -> (Session, Vec<SigPart>) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 8, "height": 8, "duration": 1})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let mut sig = vec![];
    tree_sig(&s.project, cid, 0, &mut sig);
    (s, sig)
}

#[test]
fn the_waveform_signature_of_a_freed_comp_is_not_the_next_comps() {
    let _turn = crate::common::turn();
    let (mut s, mut sig) = session_with_comp();
    for i in 0..TRIES {
        drop(s);
        let (next, next_sig) = session_with_comp();
        assert!(sig != next_sig, "try {i}: the comp of an earlier project has this one's signature");
        (s, sig) = (next, next_sig);
    }
    let cid = s.active_comp_id().unwrap();
    let mut again = vec![];
    tree_sig(&s.project, cid, 0, &mut again);
    assert!(sig == again, "the same comp keeps its signature");
}

/// The viewer's display (and snapshot) texture: a later frame at the freed
/// frame's address, under the same channel / exposure / display key, gets its own texture.
#[test]
fn the_viewer_texture_of_a_freed_frame_is_not_given_for_the_next_one() {
    let _turn = crate::common::turn();
    let ctx = egui::Context::default();
    let id = egui::Id::unique("t-viewer-display-tex");
    let load = |f: &Arc<egui::ColorImage>| ctx.load_texture("t", (**f).clone(), egui::TextureOptions::LINEAR);
    let mut shown = frame(1);
    let mut tex = stale_memo::texture(&ctx, id, &shown, 7, || load(&shown));
    for i in 0..TRIES {
        drop(shown);
        shown = frame((i % 200) as u8 + 2);
        let next = stale_memo::texture(&ctx, id, &shown, 7, || load(&shown));
        assert_ne!(next.id(), tex.id(), "try {i}: the texture of an earlier frame");
        assert_eq!(stale_memo::texture(&ctx, id, &shown, 7, || load(&shown)).id(), next.id(), "the same frame hits the memo");
        tex = next;
    }
    assert_ne!(stale_memo::texture(&ctx, id, &shown, 8, || load(&shown)).id(), tex.id(), "another key makes it again");
}
