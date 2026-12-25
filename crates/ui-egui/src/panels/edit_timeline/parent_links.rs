//! Parent links on the Edit timeline. A clip parented to another (to a Helper,
//! say) shows a thin line from its bar to its parent's while it is selected or under the pointer,
//! with a dot on the parent's end. Nothing is drawn for the other clips, so the tracks stay
//! quiet. The line's box is registered as `edit.clip.<child>.parentLink` ("Parent: <name>").

use super::*;

/// At most this many links are drawn (a Select All of hundreds of parented clips).
const MAX_LINKS: usize = 32;

/// The bar of `layer` among `hits` to link from or to: its picture's (or FX row's), else its
/// sound's.
fn bar_rect(hits: &[(Rect, Bar)], layer: LayerId) -> Option<Rect> {
    hits.iter().find(|(_, b)| b.layer == layer && b.kind != BarKind::Audio).or_else(|| hits.iter().find(|(_, b)| b.layer == layer)).map(|(r, _)| *r)
}

/// Draws the links of the selected clips and of the hovered one (`hover`) to their parents, when
/// both bars are on screen.
pub(super) fn paint(app: &mut EffectcraftApp, p: &egui::Painter, t: &Tokens, comp: &Comp, hits: &[(Rect, Bar)], hover: Option<LayerId>, lanes: Rect) {
    let sel = &app.session.state.selected_layers;
    let mut children: Vec<LayerId> = sel.iter().copied().take(MAX_LINKS).collect();
    if let Some(h) = hover.filter(|h| !children.contains(h)) {
        children.push(h);
    }
    let lp = p.with_clip_rect(lanes);
    let col = t.accent.gamma_multiply(0.85);
    let mut drawn = vec![];
    for child in children {
        let Some(l) = comp.layer(child) else { continue };
        let Some(parent) = l.parent.and_then(|id| comp.layer(id)) else { continue };
        let (Some(cr), Some(pr)) = (bar_rect(hits, child), bar_rect(hits, parent.id)) else { continue };
        // From the child's bar, near its start, straight up or down to the parent's bar.
        let x = (cr.min.x + 10.0).min(cr.center().x).clamp(lanes.min.x + 4.0, lanes.max.x - 4.0);
        let px = x.clamp(pr.min.x + 4.0, (pr.max.x - 4.0).max(pr.min.x + 4.0));
        let (from, to) = if pr.center().y < cr.center().y {
            (pos2(x, cr.min.y + 2.0), pos2(px, pr.max.y - 2.0))
        } else {
            (pos2(x, cr.max.y - 2.0), pos2(px, pr.min.y + 2.0))
        };
        let stroke = Stroke::new(1.5, col);
        if (from.x - to.x).abs() < 0.5 {
            lp.line_segment([from, to], stroke);
        } else {
            // An elbow: down (or up) from the child, then across under the parent.
            let mid = pos2(from.x, to.y);
            lp.line_segment([from, mid], stroke);
            lp.line_segment([mid, to], stroke);
        }
        lp.circle_filled(from, 2.0, col);
        lp.circle_filled(to, 3.0, col);
        let bbox = Rect::from_two_pos(from, to).expand(3.0).intersect(lanes);
        if bbox.is_positive() {
            drawn.push((child, bbox, parent.name.clone()));
        }
    }
    for (child, r, name) in drawn {
        app.auto.add(&format!("edit.clip.{}.parentLink", child.0), r, &format!("Parent: {name}"));
    }
}
