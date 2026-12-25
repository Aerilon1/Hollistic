//! custom (EffectCraft 2586): tab strips that wrap onto rows ([`DockStyle::wrap_tabs`]): the rows,
//! the body below them, drops on a tab in a lower row, tabs dragged out of one, and the overflow
//! fallback of a group too short for its rows.

use std::collections::HashMap;

use super::testing::DockDriver;
use super::*;
use crate::layout::{SplitAxis, SplitSize};
use egui::{Pos2, Rect, pos2, vec2};

const NAMES: [&str; 9] =
    ["Project", "Effect Controls", "Properties", "Effects & Presets", "Captions", "Preview", "Info", "Speech Studio", "Lip Flap"];

#[derive(Default)]
struct Bodies {
    bodies: HashMap<u32, Rect>,
}

impl DockContent<u32> for Bodies {
    fn body(&mut self, ui: &mut egui::Ui, panel: &u32) {
        self.bodies.insert(*panel, ui.max_rect());
    }
    fn logical_label(&self, panel: &u32) -> String {
        NAMES.get(*panel as usize).map_or_else(|| panel.to_string(), |name| (*name).to_string())
    }
}

type Driver = DockDriver<u32, Bodies>;

/// The panels of the group holding `panel`, in order.
fn group(layout: &Layout<u32>, panel: u32) -> Vec<u32> {
    fn find(node: &Node<u32>, panel: u32) -> Option<Vec<u32>> {
        match node {
            Node::Tabs { panels, .. } if panels.contains(&panel) => Some(panels.clone()),
            Node::Split { first, second, .. } => find(first, panel).or_else(|| find(second, panel)),
            _ => None,
        }
    }
    layout.root.as_ref().and_then(|root| find(root, panel)).unwrap_or_default()
}

/// Frame `[0]` on the left, the eight panels `1..=8` in the right frame (`right` points wide).
fn driver(wrap: bool, right: f32, height: f32) -> Driver {
    let layout = Layout {
        root: Some(Node::Split {
            axis: SplitAxis::Horizontal,
            size: SplitSize::FixedSecond(right),
            first: Box::new(Node::Tabs { panels: vec![0], active: 0 }),
            second: Box::new(Node::Tabs { panels: (1..=8).collect(), active: 0 }),
        }),
        floating: Vec::new(),
    };
    DockDriver::new(layout, Bodies::default()).with_style(move |s| s.wrap_tabs = wrap).with_area(Rect::from_min_size(Pos2::ZERO, vec2(800.0, height)))
}

fn tab(d: &Driver, panel: u32) -> Rect {
    d.hit(&Hit::Tab(panel)).unwrap_or_else(|| panic!("tab {panel} not drawn: {:?}", d.hits()))
}

/// The distinct tops of the right frame's tabs: one per row.
fn rows(d: &Driver) -> Vec<f32> {
    let mut tops: Vec<f32> = (1..=8).filter_map(|p| d.hit(&Hit::Tab(p))).map(|r| r.top()).collect();
    tops.sort_by(f32::total_cmp);
    tops.dedup_by(|a, b| (*a - *b).abs() < 0.5);
    tops
}

#[test]
fn wrapped_rows_hold_every_tab_and_the_body_starts_below_them() {
    let d = driver(true, 300.0, 600.0);
    let tops = rows(&d);
    assert!(tops.len() >= 2, "{tops:?}");
    assert!(d.hit(&Hit::Overflow(1)).is_none(), "no overflow menu while the rows fit");
    let tabs: Vec<Rect> = (1..=8).map(|p| tab(&d, p)).collect();
    for (i, a) in tabs.iter().enumerate() {
        for b in &tabs[i + 1..] {
            assert!(a.intersect(*b).area() < 0.5, "{a:?} overlaps {b:?}");
        }
    }
    let bottom = tabs.iter().map(|r| r.bottom()).fold(0.0, f32::max);
    let body = d.content.bodies.get(&1).copied().unwrap_or_else(|| panic!("body not drawn"));
    assert!((body.top() - bottom).abs() < 0.5, "body {body:?} below rows ending at {bottom}");
    assert!((bottom - tops.len() as f32 * DockStyle::default().tab_height).abs() < 0.5);
    // The drag bar is on the last row.
    let bar = d.hit(&Hit::DragBar(1)).unwrap_or_else(|| panic!("no drag bar"));
    assert!((bar.top() - tops[tops.len() - 1]).abs() < 0.5, "{bar:?} {tops:?}");
    // Off (the default): one row, the 26 pt strip.
    let d = driver(false, 300.0, 600.0);
    assert_eq!(rows(&d).len(), 1);
    assert_eq!(d.content.bodies.get(&1).map(|b| b.top()), Some(DockStyle::default().tab_height));
}

#[test]
fn a_drop_on_a_tab_in_a_lower_row_lands_before_it_and_past_the_last_tab_last() {
    let d = driver(true, 300.0, 600.0);
    let tops = rows(&d);
    let second_row: Vec<u32> = (1..=8).filter(|p| (tab(&d, *p).top() - tops[1]).abs() < 0.5).collect();
    let target = second_row[0];
    let at = tab(&d, target);
    let mut d = driver(true, 300.0, 600.0);
    let out = d.drag(tab(&d, 0).center(), pos2(at.left() + at.width() * 0.2, at.center().y));
    assert!(
        matches!(&out.actions[..], [Action::Move { panel: 0, placement: Placement::Tab { before: Some(before) }, .. }] if *before == target),
        "{:?}",
        out.actions
    );
    assert_eq!(group(&d.layout, 0).iter().position(|p| *p == 0), {
        let mut order: Vec<u32> = (1..=8).collect();
        order.insert(order.iter().position(|p| *p == target).unwrap_or(0), 0);
        order.iter().position(|p| *p == 0)
    });
    // Past the last tab, in the last row's drag bar: last.
    let mut d = driver(true, 300.0, 600.0);
    let last = tab(&d, 8);
    let out = d.drag(tab(&d, 0).center(), pos2(last.right() + 8.0, last.center().y));
    assert!(matches!(&out.actions[..], [Action::Move { panel: 0, placement: Placement::Tab { before: None }, .. }]), "{:?}", out.actions);
}

#[test]
fn a_tab_dragged_out_of_a_lower_row_moves_to_the_other_frame() {
    let d = driver(true, 300.0, 600.0);
    let tops = rows(&d);
    let lower = (1..=8).find(|p| tab(&d, *p).top() > tops[0] + 0.5).unwrap_or(8);
    let mut d = driver(true, 300.0, 600.0);
    let body = d.content.bodies.get(&0).copied().unwrap_or(Rect::NOTHING);
    let out = d.drag(tab(&d, lower).center(), body.center());
    assert!(
        matches!(&out.actions[..], [Action::Move { panel, anchor: 0, placement: Placement::Tab { .. } | Placement::Split(Zone::Center) }] if *panel == lower),
        "{:?}",
        out.actions
    );
    assert!(group(&d.layout, 0).contains(&lower));
    // The rows close up: every remaining tab is still drawn.
    d.settle();
    assert!((1..=8).filter(|p| *p != lower).all(|p| d.hit(&Hit::Tab(p)).is_some()));
}

#[test]
fn a_group_too_short_for_its_rows_falls_back_to_the_overflow_menu() {
    // 60 pt tall: no room for a second row above the 40 pt body.
    let d = driver(true, 300.0, 60.0);
    assert_eq!(rows(&d).len(), 1);
    assert!(d.hit(&Hit::Overflow(1)).is_some(), "{:?}", d.hits());
    assert!(d.hit(&Hit::Tab(1)).is_some(), "the active tab stays");
}

#[test]
fn the_insertion_mark_stands_in_the_row_of_the_tab_it_is_before() {
    let tab_at = |x: f32, y: f32| Rect::from_min_size(pos2(x, y), vec2(100.0, 26.0));
    let target = DropTarget {
        anchor: 1u32,
        rect: Rect::from_min_size(Pos2::ZERO, vec2(200.0, 300.0)),
        tab_strip: Some(Rect::from_min_size(Pos2::ZERO, vec2(200.0, 52.0))),
        tabs: vec![(1, tab_at(0.0, 0.0)), (2, tab_at(100.0, 0.0)), (3, tab_at(0.0, 26.0))],
        allow_splits: true,
        accepts_tabs: true,
        right_to_left: false,
    };
    let mark = tab_insertion_marker(&target, Some(&3)).unwrap_or(Rect::NOTHING);
    assert_eq!((mark.top(), mark.bottom()), (26.0, 52.0), "{mark:?}");
    assert!(mark.center().x <= 1.5, "{mark:?}");
    let end = tab_insertion_marker(&target, None).unwrap_or(Rect::NOTHING);
    assert_eq!((end.top(), end.bottom()), (26.0, 52.0), "{end:?}");
    assert!((end.center().x - 100.0).abs() < 1.5, "after tab 3, not the first row's end: {end:?}");
    // A pointer in the second row, left of tab 3's middle, lands before it.
    let out = resolve_drop(&9, pos2(20.0, 40.0), std::slice::from_ref(&target), SIDE_EDGE_ZONE_DEPTH);
    assert!(matches!(out.map(|p| p.placement), Some(Placement::Tab { before: Some(3) })));
    // One row: the strip's whole height, as before.
    let one = DropTarget { tab_strip: Some(Rect::from_min_size(Pos2::ZERO, vec2(200.0, 26.0))), tabs: target.tabs[..2].to_vec(), ..target };
    let end = tab_insertion_marker(&one, None).unwrap_or(Rect::NOTHING);
    assert_eq!((end.top(), end.bottom()), (0.0, 26.0));
    assert!((end.center().x - 199.0).abs() < 1.5, "{end:?}");
}
