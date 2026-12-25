//! Dock tab strips wrap onto more rows (the vendored craft-ui). The Edit
//! workspace's right frame with the user's tab set (Effect Controls, Properties, Effects & Presets,
//! Captions, Preview, Info, Character, Paragraph), swept from narrow to full width and
//! drag-resized frame by frame: no tab overlaps another, no label is cut while its row has room,
//! every row reaches the frame's edge (the last one through the drag bar), the body starts below
//! the rows, and the row count only changes at the breakpoints, falling as the frame widens.

use craft_ui::docking::{Divider, DockArea, Hit};
use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::{self, PanelKind, SplitSize, TAB_STRIP};
use effectcraft_ui_egui::dock_ui::{DRAG_BAR_W, area_id};
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, vec2};
use egui_kittest::Harness;

const RIGHT: [PanelKind; 8] = [
    PanelKind::EffectControls,
    PanelKind::Progress, // In the AI Engine panel's place (gone), a title about as long
    PanelKind::EffectsPresets,
    PanelKind::Captions,
    PanelKind::Preview,
    PanelKind::Info,
    PanelKind::Character,
    PanelKind::Markers,
];
const WINDOW: f32 = 1600.0;
/// dock_ui's ≡ header of a panel without a viewer lock (`MENU_W`).
const HEADER: f32 = 26.0;
/// craft-ui's room around a tab's label (`TAB_PADDING`).
const PADDING: f32 = 24.0;

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut app = EffectcraftApp::new(Session::default());
    app.ui.start_screen = false;
    let mut h = Harness::builder().with_size(vec2(WINDOW, 1000.0)).with_max_steps(100_000).build_eframe(move |_| app);
    h.run_steps(3);
    h
}

fn set_left(h: &mut Harness<'_, EffectcraftApp>, left: f32) {
    h.state_mut().ui.dock = dock::docked(dock::hsplit(SplitSize::FixedFirst(left), dock::tabs(&[PanelKind::Project], 0), dock::tabs(&RIGHT, 0)));
    h.run_steps(3);
}

/// What the right frame's strip drew in the last frame.
#[derive(Debug)]
struct Strip {
    /// The strip's left and right edges and top.
    left: f32,
    right: f32,
    top: f32,
    /// `(panel, rect)` of each drawn tab.
    tabs: Vec<(PanelKind, Rect)>,
    bar: Rect,
    overflow: bool,
}

impl Strip {
    fn width(&self) -> f32 {
        self.right - self.left
    }
    /// The tabs' rows, top to bottom, each left to right.
    fn rows(&self) -> Vec<Vec<(PanelKind, Rect)>> {
        let mut tops: Vec<f32> = self.tabs.iter().map(|(_, r)| r.top()).collect();
        tops.sort_by(f32::total_cmp);
        tops.dedup_by(|a, b| (*a - *b).abs() < 0.5);
        tops.iter()
            .map(|top| {
                let mut row: Vec<_> = self.tabs.iter().filter(|(_, r)| (r.top() - top).abs() < 0.5).copied().collect();
                row.sort_by(|a, b| a.1.left().total_cmp(&b.1.left()));
                row
            })
            .collect()
    }
}

fn strip(h: &Harness<'_, EffectcraftApp>) -> Strip {
    let hits = DockArea::<PanelKind>::hit_rects(&h.ctx, area_id());
    let find = |want: &Hit<PanelKind>| hits.iter().find(|(hit, _)| hit == want).map(|(_, r)| *r);
    let border = find(&Hit::Border(RIGHT[0])).unwrap_or_else(|| panic!("no top border band: {hits:?}"));
    let tabs = RIGHT.iter().filter_map(|p| find(&Hit::Tab(*p)).map(|r| (*p, r))).collect();
    Strip {
        left: border.left(),
        right: border.right() + HEADER,
        top: border.top(),
        tabs,
        bar: find(&Hit::DragBar(RIGHT[0])).unwrap_or(Rect::NOTHING),
        overflow: find(&Hit::Overflow(RIGHT[0])).is_some(),
    }
}

/// Each tab's label width plus its padding, as the strip measures it.
fn natural(h: &Harness<'_, EffectcraftApp>, panel: PanelKind) -> f32 {
    let label =
        h.state().auto.elements.iter().find(|e| e.id == format!("panel.tab.{}", panel.id())).map_or_else(|| panel.title().to_string(), |e| e.label.clone());
    h.ctx.fonts_mut(|f| f.layout_no_wrap(label, effectcraft_ui_egui::theme::Tokens::ui(12.0), egui::Color32::WHITE).size().x) + PADDING
}

/// The checks every frame of the strip passes; returns its row count.
fn check(h: &Harness<'_, EffectcraftApp>, s: &Strip) -> usize {
    let w = s.width();
    assert!(!s.overflow, "no overflow menu in a tall frame at {w}: {s:?}");
    assert_eq!(s.tabs.len(), RIGHT.len(), "every tab drawn at {w}: {s:?}");
    for (i, (a, ra)) in s.tabs.iter().enumerate() {
        for (b, rb) in &s.tabs[i + 1..] {
            assert!(ra.intersect(*rb).area() < 0.5, "{a:?} overlaps {b:?} at {w}: {s:?}");
        }
    }
    let rows = s.rows();
    for (i, row) in rows.iter().enumerate() {
        let last = i + 1 == rows.len();
        let end = if i == 0 { s.right - HEADER } else { s.right };
        let top = s.top + TAB_STRIP * i as f32;
        let mut x = s.left;
        for (panel, r) in row {
            assert!((r.left() - x).abs() < 0.5, "gap or overlap before {panel:?} in row {i} at {w}: {s:?}");
            assert!((r.top() - top).abs() < 0.5 && (r.height() - TAB_STRIP).abs() < 0.5, "{panel:?} off its row at {w}: {r:?}");
            x = r.right();
            let natural = natural(h, *panel);
            if r.width() + 0.5 < natural {
                let room = end - s.left - if last { DRAG_BAR_W } else { 0.0 };
                assert!(row.len() == 1 && natural > room - 0.5, "{panel:?} cut to {} of {natural} while row {i} has room, at {w}: {s:?}", r.width());
            }
        }
        if last {
            // The drag bar runs from the last tab to the frame's edge.
            assert!((s.bar.left() - x).abs() < 0.5 && (s.bar.right() - end).abs() < 0.5, "bar {:?} after {x} to {end} at {w}", s.bar);
            assert!((s.bar.top() - top).abs() < 0.5, "bar on the last row at {w}: {:?}", s.bar);
        } else {
            assert!((x - end).abs() < 0.5, "row {i} ends at {x}, not {end}, at {w}: {s:?}");
        }
    }
    // The body starts below the rows: nothing of the strip is drawn lower.
    let bottom = s.tabs.iter().map(|(_, r)| r.bottom()).fold(s.bar.bottom(), f32::max);
    assert!((bottom - (s.top + TAB_STRIP * rows.len() as f32)).abs() < 0.5, "strip bottom {bottom} at {w}");
    rows.len()
}

#[test]
fn the_right_frames_tabs_wrap_across_every_width_without_cutting_or_dead_space() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let mut samples: Vec<(f32, usize)> = Vec::new();
    let sample = |h: &mut Harness<'_, EffectcraftApp>, left: f32| {
        set_left(h, left);
        let s = strip(h);
        let rows = check(h, &s);
        (s.width(), rows)
    };
    // Coarse steps from full width (the left frame at its least) to narrow, then 1 px steps
    // across each breakpoint.
    let lefts: Vec<f32> = (0..).map(|k| 120.0 + 16.0 * k as f32).take_while(|l| *l <= WINDOW - 140.0).collect();
    let coarse: Vec<(f32, (f32, usize))> = lefts.iter().map(|l| (*l, sample(&mut h, *l))).collect();
    for pair in coarse.windows(2) {
        let [(l0, (_, r0)), (l1, (_, r1))] = pair else { continue };
        if r0 != r1 {
            let mut l = *l0 + 1.0;
            while l < *l1 {
                samples.push(sample(&mut h, l));
                l += 1.0;
            }
        }
    }
    samples.extend(coarse.iter().map(|(_, s)| *s));
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let rows: Vec<usize> = samples.iter().map(|(_, r)| *r).collect();
    assert!(rows.windows(2).all(|p| p[1] <= p[0]), "rows fall as the frame widens: {samples:?}");
    assert!(rows.first().is_some_and(|r| *r >= 3), "a narrow frame wraps onto 3+ rows: {samples:?}");
    assert_eq!(rows.last(), Some(&1), "a wide frame has one row: {samples:?}");
}

#[test]
fn a_live_drag_resize_changes_rows_only_at_breakpoints_and_never_flickers() {
    let _turn = crate::common::turn();
    let mut h = harness();
    set_left(&mut h, WINDOW - 220.0);
    let hits = DockArea::<PanelKind>::hit_rects(&h.ctx, area_id());
    let gutter =
        hits.iter().find(|(hit, _)| *hit == Hit::Divider(Divider::Split(Vec::new()))).map(|(_, r)| r.center()).unwrap_or_else(|| panic!("no gutter: {hits:?}"));
    let press = |h: &mut Harness<'_, EffectcraftApp>, pos: Pos2, pressed: bool| {
        h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    };
    h.event(Event::PointerMoved(gutter));
    h.step();
    press(&mut h, gutter, true);
    // Widen the right frame 3 px a frame, then narrow it back the same way.
    let mut frames: Vec<(f32, usize, f32)> = Vec::new();
    let span = 900.0;
    let steps = (span / 3.0) as usize;
    for k in (1..=steps).chain((0..steps).rev()) {
        h.event(Event::PointerMoved(gutter - vec2(3.0 * k as f32, 0.0)));
        h.step();
        let s = strip(&h);
        let rows = check(&h, &s);
        frames.push((s.width(), rows, s.top + TAB_STRIP * rows as f32));
    }
    press(&mut h, gutter, false);
    let (out, back) = frames.split_at(steps);
    assert!(out.windows(2).all(|p| p[1].0 >= p[0].0 - 0.5 && p[1].1 <= p[0].1), "widening: rows only fall: {out:?}");
    assert!(back.windows(2).all(|p| p[1].0 <= p[0].0 + 0.5 && p[1].1 >= p[0].1), "narrowing: rows only grow: {back:?}");
    assert!(out.first().is_some_and(|f| f.1 >= 3) && out.last().is_some_and(|f| f.1 == 1), "the drag crosses every breakpoint: {out:?}");
    // A width has one layout whichever way the drag passed it (no state between frames), and
    // the body's top follows the rows.
    for (w, rows, body) in back {
        for (w2, rows2, body2) in out.iter().filter(|f| (f.0 - w).abs() < 0.25) {
            assert_eq!((rows, body), (rows2, body2), "{w} vs {w2}");
        }
    }
}

/// After an upstream bump of craft-libs (`vendor/craft-libs/SOURCE.md`), re-vendor
/// `vendor/craft-ui` at the same rev (its PATCHES.md).
#[test]
fn the_vendored_craft_ui_is_at_the_pinned_rev() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let rev = read("vendor/craft-libs/REV");
    assert_eq!(
        read("vendor/craft-ui/REV").trim(),
        rev.trim(),
        "vendor/craft-libs moved to another rev: re-vendor vendor/craft-ui (PATCHES.md) and set its REV"
    );
    let manifest = read("Cargo.toml");
    let line = manifest.lines().find(|l| l.starts_with("craft-ui = {")).unwrap_or_else(|| panic!("no craft-ui row in Cargo.toml"));
    assert!(line.contains("path = \"vendor/craft-ui\""), "the workspace craft-ui is the patched copy: {line}");
    let ui = read("vendor/craft-ui/Cargo.toml");
    for dep in ["craft-fonts-build", "craft-i18n"] {
        let row = ui.lines().find(|l| l.starts_with(&format!("{dep} = {{"))).unwrap_or_else(|| panic!("no {dep} row in vendor/craft-ui/Cargo.toml"));
        assert!(row.contains("path = \"../craft-libs/crates/"), "{dep} comes from vendor/craft-libs: {row}");
    }
}
