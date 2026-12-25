//! Bars that add nothing on screen aren't drawn.
//!
//! Zoomed out on a two-hour Single-word caption track the Edit timeline drew all 9 835 caption
//! bars every frame, about 15 to a pixel column (each at least 2 px wide), and while it played
//! that drawing was most of each UI frame (15-45 ms). A narrow bar that lies inside the whole
//! pixels the last bar drawn on its row covered is now skipped: it keeps its hit area (a click
//! there picks the topmost bar, as before), but isn't drawn or registered (its automation rect,
//! word ticks, badges and tabs: registering 9 835 rects alone took ~10 ms a frame). Zoomed in it
//! draws again. Selected and hovered bars always draw.

use std::cell::Cell;
use std::collections::HashMap;

use effectcraft_engine::project::edit_sequence::{Bar, BarKind};
use egui::Rect;

/// Bars at most this wide (points) can be skipped; wider ones always draw (a clip inside a wider
/// one on its row, a transition's, shows its own name).
const NARROW: f32 = 4.0;

thread_local! {
    /// (drawn, skipped) bars of the last frame this thread drew an Edit timeline in.
    static LAST: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// The pixels covered on each row so far this frame (`(kind, lane, row)` → whole-pixel span of
/// the last bar drawn there).
#[derive(Default)]
pub(super) struct Cover {
    rows: HashMap<(BarKind, u16, u16), (f32, f32)>,
    drawn: usize,
    skipped: usize,
}

impl Cover {
    /// Whether bar `b` at `r` adds nothing on screen (see the module docs); `always` (selected,
    /// hovered) draws it anyway. A bar that draws becomes its row's last.
    pub(super) fn hidden(&mut self, b: &Bar, r: Rect, always: bool) -> bool {
        let span = (r.min.x.floor(), r.max.x.ceil());
        let key = (b.kind, b.lane, b.row);
        if !always
            && r.width() <= NARROW
            && let Some(&(a, z)) = self.rows.get(&key)
            && span.0 >= a
            && span.1 <= z
        {
            self.skipped += 1;
            return true;
        }
        self.rows.insert(key, span);
        self.drawn += 1;
        false
    }

    /// The frame's bars are done: remember the counts ([`last_frame`]).
    pub(super) fn finish(&self) {
        LAST.with(|c| c.set((self.drawn, self.skipped)));
    }
}

/// (drawn, skipped) bars of the last Edit timeline this thread drew (for tests).
pub fn last_frame() -> (usize, usize) {
    LAST.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::project::LayerId;
    use egui::{pos2, vec2};

    fn bar(row: u16) -> Bar {
        Bar { layer: LayerId(1), kind: BarKind::Video, lane: 0, row, virtual_lane: false }
    }

    fn at(x: f32, w: f32) -> Rect {
        Rect::from_min_size(pos2(x, 10.0), vec2(w, 40.0))
    }

    #[test]
    fn a_narrow_bar_inside_the_last_drawn_one_on_its_row_is_skipped() {
        let mut c = Cover::default();
        assert!(!c.hidden(&bar(0), at(100.2, 2.0), false), "the first draws: covers 100..103");
        assert!(c.hidden(&bar(0), at(100.3, 2.0), false), "inside 100..103");
        assert!(c.hidden(&bar(0), at(100.9, 2.0), false));
        assert!(!c.hidden(&bar(0), at(101.1, 2.0), false), "101..104 reaches a new pixel");
        assert!(!c.hidden(&bar(1), at(101.2, 2.0), false), "another row");
        assert!(!c.hidden(&bar(0), at(101.2, 2.0), true), "selected or hovered: drawn");
        // A clip inside a wide one shows its own name: drawn.
        assert!(!c.hidden(&bar(1), at(200.0, 300.0), false));
        assert!(!c.hidden(&bar(1), at(210.0, 100.0), false));
        assert_eq!((c.drawn, c.skipped), (6, 2));
        c.finish();
        assert_eq!(last_frame(), (6, 2));
    }
}
