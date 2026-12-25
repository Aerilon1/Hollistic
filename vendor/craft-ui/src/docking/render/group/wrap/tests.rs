//! custom (EffectCraft 2586): the wrapped strip's layout as a pure function.

use super::*;

const HEADER: f32 = 26.0;
const GRAB: f32 = 12.0;
const MIN: f32 = 54.0;

fn layout(widths: &[f32], width: f32) -> Rows {
    wrap(widths, 0, 0.0, width, HEADER, 99, GRAB, MIN)
}

fn row_of(rows: &Rows, row: usize) -> Vec<(Item, f32, f32)> {
    rows.placed.iter().filter(|(_, r, _, _)| *r == row).map(|(item, _, x, w)| (*item, *x, *w)).collect()
}

fn room(row: usize, width: f32) -> f32 {
    if row == 0 { width - HEADER } else { width }
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 0.01
}

/// The Edit workspace's right frame in the user's layout, at 12 pt (label widths + 24 pt).
const RIGHT_DOCK: [f32; 8] = [104.0, 81.0, 129.0, 82.0, 77.0, 54.0, 107.0, 74.0];

#[test]
fn tabs_that_fit_keep_their_widths_on_one_row_and_the_rest_is_the_drag_bar() {
    let rows = layout(&[60.0, 80.0], 400.0);
    assert_eq!(rows.rows, 1);
    assert_eq!(row_of(&rows, 0), vec![(Item::Tab(0), 0.0, 60.0), (Item::Tab(1), 60.0, 80.0)]);
    assert_eq!(rows.bar, (0, 140.0, 400.0 - HEADER - 140.0));
    assert!(rows.overflow.is_empty());
}

#[test]
fn a_tab_that_does_not_fit_starts_a_row_and_the_full_rows_reach_the_end() {
    // Row 0 has 174 pt: 60 + 80 fit, 100 does not; row 1 (200 pt, under the header too): 100 + 70.
    let rows = layout(&[60.0, 80.0, 100.0, 70.0], 200.0);
    assert_eq!(rows.rows, 2);
    let first = row_of(&rows, 0);
    assert_eq!(first.iter().map(|(item, _, _)| *item).collect::<Vec<_>>(), vec![Item::Tab(0), Item::Tab(1)]);
    // The 34 pt left over stretch both tabs, so the row reaches the header.
    assert!(near(first[0].2, 77.0) && near(first[1].1, 77.0) && near(first[1].1 + first[1].2, 174.0), "{first:?}");
    // The last row keeps natural widths; the drag bar takes the rest.
    assert_eq!(row_of(&rows, 1), vec![(Item::Tab(2), 0.0, 100.0), (Item::Tab(3), 100.0, 70.0)]);
    assert_eq!(rows.bar, (1, 170.0, 30.0));
}

#[test]
fn the_last_row_keeps_room_for_the_drag_bar() {
    // 100 + 95 leave 5 pt on row 1, less than the bar: 95 moves to a row of its own.
    let rows = layout(&[150.0, 100.0, 95.0], 200.0);
    assert_eq!(rows.rows, 3, "{rows:?}");
    assert_eq!(row_of(&rows, 2), vec![(Item::Tab(2), 0.0, 95.0)]);
    assert!(near(row_of(&rows, 1)[0].2, 200.0));
    assert_eq!(rows.bar, (2, 95.0, 105.0));
    // A tab alone on the last row gives the bar its room.
    let rows = layout(&[196.0], 200.0);
    assert_eq!(row_of(&rows, 0), vec![(Item::Tab(0), 0.0, 200.0 - HEADER - GRAB)]);
}

#[test]
fn a_tab_wider_than_a_whole_row_is_cut_to_the_row() {
    let rows = layout(&[60.0, 500.0, 60.0], 300.0);
    assert_eq!(rows.rows, 3);
    let second = row_of(&rows, 1);
    assert_eq!(second, vec![(Item::Tab(1), 0.0, 300.0)]);
}

#[test]
fn the_extra_tabs_wrap_with_the_panel_tabs_after_them() {
    let rows = wrap(&[80.0, 80.0], 0, 120.0, 200.0, HEADER, 99, GRAB, MIN);
    assert_eq!(rows.rows, 2);
    assert_eq!(rows.placed.last().map(|p| (p.0, p.1, p.2, p.3)), Some((Item::Extra, 1, 0.0, 120.0)));
    assert_eq!(rows.bar, (1, 120.0, 80.0));
}

#[test]
fn rows_the_group_has_no_room_for_fall_back_to_the_single_row_fit() {
    let widths = [100.0, 100.0, 100.0, 100.0];
    let one = wrap(&widths, 2, 0.0, 250.0, HEADER, 1, GRAB, MIN);
    assert_eq!(one.rows, 1);
    let fit = fit_with_extra(&widths, 2, 250.0 - HEADER - GRAB, 0.0, MIN).0;
    let shown: Vec<(Item, usize, f32, f32)> = one.placed.iter().filter(|p| matches!(p.0, Item::Tab(_))).copied().collect();
    assert_eq!(shown.iter().map(|p| (p.0, p.3)).collect::<Vec<_>>(), fit.shown.iter().map(|(i, w)| (Item::Tab(*i), *w)).collect::<Vec<_>>());
    assert_eq!(one.overflow, fit.overflow);
    assert!(one.placed.iter().any(|p| p.0 == Item::Overflow), "{one:?}");
    // Two rows allowed: the first is wrapped, the second fits the rest; the active tab is shown.
    let two = wrap(&widths, 3, 0.0, 250.0, HEADER, 2, GRAB, MIN);
    assert_eq!(two.rows, 2);
    assert!(two.placed.iter().any(|p| p.0 == Item::Tab(3)), "{two:?}");
    assert!(two.placed.iter().all(|p| p.1 < 2));
}

/// Every width from narrow to wide (quarter-point steps): no overlaps, rows reach their ends, no
/// tab is cut while its row has room, and the row count only falls as the strip widens.
#[test]
fn a_sweep_across_widths_never_overlaps_or_cuts_early_and_rows_only_fall() {
    let mut previous = usize::MAX;
    let mut width = 60.0;
    while width <= 900.0 {
        let rows = layout(&RIGHT_DOCK, width);
        assert_eq!(rows, layout(&RIGHT_DOCK, width), "pure at {width}");
        assert!(rows.rows <= previous, "rows grew at {width}: {} after {previous}", rows.rows);
        previous = rows.rows;
        for row in 0..rows.rows {
            let items = row_of(&rows, row);
            assert!(!items.is_empty(), "empty row {row} at {width}");
            let mut x = 0.0;
            for (item, at, w) in &items {
                assert!(near(*at, x), "gap or overlap in row {row} at {width}: {items:?}");
                x = at + w;
                if let Item::Tab(i) = item {
                    let natural = RIGHT_DOCK[*i];
                    // Narrower than its label only when the label is wider than the whole row
                    // (less the bar's room on the last row).
                    if *w + 0.01 < natural {
                        let last = row + 1 == rows.rows;
                        let limit = room(row, width) - if last { GRAB } else { 0.0 };
                        assert!(items.len() == 1 && natural > limit - 0.01, "{i} cut to {w} at {width}: {items:?}");
                    }
                }
            }
            if row + 1 < rows.rows {
                assert!(near(x, room(row, width)), "row {row} ends at {x} of {} at {width}", room(row, width));
            } else {
                assert_eq!(rows.bar.0, row);
                assert!(near(rows.bar.1, x) && near(rows.bar.1 + rows.bar.2, room(row, width)), "bar {:?} at {width}", rows.bar);
                assert!(rows.bar.2 + 0.01 >= GRAB, "bar {:?} at {width}", rows.bar);
            }
        }
        width += 0.25;
    }
    assert_eq!(previous, 1, "everything fits on one row when wide");
}

#[test]
fn hostile_sizes_give_one_row_and_no_nans() {
    for width in [f32::NAN, f32::INFINITY, -5.0, 0.0] {
        let rows = wrap(&[f32::NAN, -3.0, 50.0], 9, f32::INFINITY, width, f32::NAN, 0, f32::NAN, f32::NAN);
        assert!(rows.rows >= 1);
        assert!(rows.placed.iter().all(|p| p.2.is_finite() && p.3.is_finite() && p.3 >= 0.0), "{rows:?}");
    }
}
