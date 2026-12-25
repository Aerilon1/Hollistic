//! The Transitions panel's At the cut choice rides on the tile's `clip.transition`
//! command (and on nothing else).

use effectcraft_ui_egui::panels::edit_timeline::transition_fit::{set_align, with_align};
use effectcraft_ui_egui::panels::transitions_panel::Tile;
use serde_json::json;

#[test]
fn the_chosen_alignment_is_in_the_tile_command() {
    let ctx = egui::Context::default();
    let tile = Tile::all()[0];
    let cmd = |ctx: &egui::Context| with_align(ctx, tile.command(7, false, 0.5));
    assert!(cmd(&ctx).1.get("align").is_none(), "Centre: the engine centres as far as the handles allow");
    set_align(&ctx, 1);
    assert_eq!(cmd(&ctx).1["align"], json!("start"));
    set_align(&ctx, 2);
    assert_eq!(cmd(&ctx).1["align"], json!("end"));
    // A fade isn't a cut transition.
    let fade = with_align(&ctx, Tile::FadeIn.command(7, false, 0.5));
    assert!(fade.1.get("align").is_none());
}
