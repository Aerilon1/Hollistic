//! The caption tracks of a copy of a sequence in another shape (Make 9:16 / 1:1 / 4:5
//! Version). Before, every track got the same safe-zone placement and kept its sizes, so the
//! spoken-language track, its English translation and any hidden track landed on top of one
//! another in the narrow frame.
//!
//! Only the tracks shown are laid out: placed for the new shape (its safe zone), stacked one
//! block apart (the spoken words at the bottom, translations above them), and their text sized
//! for the new frame (sizes are fractions of the comp height: the same pixel size, a little
//! larger in a portrait frame, which is read on a phone). Hidden tracks are left alone.

use effectcraft_project::caption_theme::CaptionTheme;
use effectcraft_project::captions::{Anchor, CaptionTrack, Placement, SafeZone, Task};

use crate::translate::{block_height, moved_up};

/// How much larger text is set in a portrait frame than its pixel size in the original.
const PORTRAIT_BOOST: f64 = 1.2;

/// The factor a size (a fraction of the comp height) is multiplied by from a `from` frame to a
/// `to` frame (width, height).
pub fn size_factor(from: (u32, u32), to: (u32, u32)) -> f64 {
    let (fh, tw, th) = (f64::from(from.1.max(1)), f64::from(to.0.max(1)), f64::from(to.1.max(1)));
    fh / th * if th > tw { PORTRAIT_BOOST } else { 1.0 }
}

fn scale_theme(theme: &mut CaptionTheme, k: f64) {
    theme.text.size = (theme.text.size * k).clamp(0.005, 0.2);
    theme.stroke.width = (theme.stroke.width * k).clamp(0.0, 0.05);
}

/// Lay out `tracks` for a `to` frame made from a `from` one: those `shown` says are visible are
/// placed for `to` (in `zone`), stacked without overlapping and resized; the others are left as
/// they are.
pub fn lay_out(tracks: &mut [CaptionTrack], shown: &dyn Fn(&CaptionTrack) -> bool, from: (u32, u32), to: (u32, u32), zone: SafeZone) {
    let k = size_factor(from, to);
    let mut at = Placement { safe_zone: zone, ..Placement::for_comp(to.0, to.1) };
    let mut order: Vec<usize> = (0..tracks.len()).filter(|i| tracks.get(*i).is_some_and(shown)).collect();
    // The spoken words at the bottom, their translations above them.
    order.sort_by_key(|i| tracks.get(*i).is_some_and(|t| t.task == Task::Translate));
    // The height of the block placed last (comp heights).
    let mut below: Option<f64> = None;
    for i in order {
        let Some(t) = tracks.get_mut(i) else { continue };
        for theme in t.themes.values_mut() {
            scale_theme(theme, k);
        }
        let height = block_height(t.track_theme(), lines_of(t));
        if let Some(h) = below {
            at = above(&at, h, height);
        }
        for theme in t.themes.values_mut() {
            if let Some(pl) = theme.layout.placement.as_mut() {
                *pl = Placement { h_anchor: pl.h_anchor, ..at };
            }
        }
        t.placement = Placement { h_anchor: t.placement.h_anchor, ..at };
        below = Some(height);
    }
}

/// The most lines a track's captions take: its rules', its theme's, and at least two (a line too
/// long for its width wraps onto a second).
fn lines_of(t: &CaptionTrack) -> u8 {
    t.rules.lines.max(t.track_theme().layout.lines.unwrap_or(1)).max(2)
}

/// `pl` moved up so a block `upper` high placed there clears one `lower` high placed at `pl`: a
/// block anchored by its centre (Custom, Centre) moves by half of each, one hemmed to an edge by
/// the lower block ([`moved_up`]).
fn above(pl: &Placement, lower: f64, upper: f64) -> Placement {
    match pl.anchor {
        Anchor::Custom(f) => Placement { anchor: Anchor::Custom((f - (lower + upper) / 2.0).max(0.0)), ..*pl },
        Anchor::Centre => Placement { anchor: Anchor::Custom((0.5 - (lower + upper) / 2.0).max(0.0)), ..*pl },
        Anchor::Bottom | Anchor::Top => moved_up(pl, lower),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_project::captions::{Anchor, Mode};

    fn top_of(pl: &Placement) -> f64 {
        match pl.anchor {
            Anchor::Custom(f) => f,
            _ => f64::NAN,
        }
    }

    #[test]
    fn shown_tracks_stack_and_hidden_ones_stay() {
        let mut spoken = CaptionTrack::new(1, Mode::Long, 1920, 1080);
        let mut english = spoken.clone();
        english.id = 3;
        english.task = Task::Translate;
        let mut hidden = spoken.clone();
        hidden.id = 2;
        hidden.video_off = true;
        spoken.id = 1;
        let before = hidden.clone();
        // The order the tester's project had: source, hidden copy, English.
        let mut tracks = vec![english.clone(), hidden, spoken.clone()];
        lay_out(&mut tracks, &|t| !t.video_off, (1920, 1080), (1080, 1920), SafeZone::TikTok);
        assert_eq!(tracks[1], before, "a hidden track is left alone");
        let (en, sp) = (&tracks[0], &tracks[2]);
        assert_eq!((sp.placement.safe_zone, en.placement.safe_zone), (SafeZone::TikTok, SafeZone::TikTok));
        // The spoken track sits lowest; the English one a whole block above it.
        let gap = top_of(&sp.placement) - top_of(&en.placement);
        assert!(gap >= block_height(sp.track_theme(), sp.rules.lines) - 1e-9, "{gap}");
        // Text is about as many pixels high as before, a little larger for a phone.
        let px = |t: &CaptionTrack, h: f64| t.track_theme().text.size * h;
        let was = spoken.track_theme().text.size * 1080.0;
        assert!((px(sp, 1920.0) / was - PORTRAIT_BOOST).abs() < 1e-9);
        // A square copy keeps the pixel size.
        assert!((size_factor((1920, 1080), (1080, 1080)) - 1.0).abs() < 1e-12);
    }
}
