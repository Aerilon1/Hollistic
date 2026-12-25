//! Cut to Active Speaker's edit of the picture track (the engine's
//! `edit.cutToSpeaker` plans the shots with `effectcraft_cuts::speaker_cut` and runs this inside
//! one `with_seq`): which piece of each picture-track clip becomes which picture, the splits, and
//! the copies of the other cameras' clips.

use std::collections::HashSet;

use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_time::Tick;

use crate::{expand_links, inside_transition, relink_tails, split_at};

/// A picture: a clip of the sequence or a Project item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pic {
    Clip(LayerId),
    Item(ItemId),
    /// Every picture clip on this video track (0 = V1): a camera recorded in
    /// several clips.
    Lane(u16),
}

/// The picture clips on video track `lane` (not buses, not empty), by in point.
pub fn lane_clips(comp: &Comp, lane: u16) -> Vec<&Layer> {
    let mut v: Vec<&Layer> = comp
        .layers
        .iter()
        .filter(|l| l.clip.as_ref().and_then(|m| m.video) == Some(lane) && !effectcraft_project::edit_sequence::is_bus(l) && l.out_point > l.in_point)
        .collect();
    v.sort_by_key(|l| l.in_point);
    v
}

/// The clips another picture-track clip `base` may show for `pic`: the picture
/// clip, or every clip of the picture's track (none when it is `base` or `base`'s own track).
fn pic_clips<'a>(comp: &'a Comp, base: &Layer, pic: Option<&Pic>) -> Vec<&'a Layer> {
    match pic {
        Some(Pic::Clip(pid)) if *pid != base.id => comp.layer(*pid).into_iter().collect(),
        Some(Pic::Lane(n)) if base.clip.as_ref().and_then(|m| m.video) != Some(*n) => lane_clips(comp, *n),
        _ => vec![],
    }
}

/// What a piece of the picture track becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Assign {
    /// Its own clip's picture.
    Keep,
    /// A copy of that clip (another camera).
    Copy(LayerId),
    /// That Project item (the engine runs `clip.replace` on these pieces).
    Item(ItemId),
}

/// One picture-track clip's pieces: (start, end, what it becomes), back to back.
pub type Pieces = Vec<(Tick, Tick, Assign)>;

/// The pieces each clip of `base` (the picture track) is cut into for `shots` (comp time, each
/// with its picture; `None`: the clip keeps its own). A picture clip covers only where it plays
/// (the rest keeps the track's own picture); no cut falls inside a transition (the piece before
/// it carries on); neighbours with the same picture are one piece.
pub fn assignments(comp: &Comp, base: &[LayerId], shots: &[(Tick, Tick, Option<Pic>)]) -> Vec<(LayerId, Pieces)> {
    let mut out = vec![];
    for id in base {
        let Some(bl) = comp.layer(*id) else { continue };
        let mut segs: Pieces = vec![];
        let mut push = |a: Tick, b: Tick, x: Assign| {
            if b <= a {
                return;
            }
            match segs.last_mut() {
                Some(l) if l.2 == x && l.1 == a => l.1 = b,
                _ => segs.push((a, b, x)),
            }
        };
        for (s0, s1, pic) in shots {
            let (a, b) = ((*s0).max(bl.in_point), (*s1).min(bl.out_point));
            if b <= a {
                continue;
            }
            match pic {
                Some(Pic::Item(item)) if bl.source.item() != Some(*item) => push(a, b, Assign::Item(*item)),
                // A track's clips one after another (a clip picture: just it).
                _ => {
                    let mut at = a;
                    for pl in pic_clips(comp, bl, pic.as_ref()) {
                        let (c0, c1) = (at.max(pl.in_point), b.min(pl.out_point));
                        if c1 > c0 {
                            push(at, c0, Assign::Keep);
                            push(c0, c1, Assign::Copy(pl.id));
                            at = c1;
                        }
                    }
                    push(at, b, Assign::Keep);
                }
            }
        }
        let mut kept: Pieces = vec![];
        for sg in segs {
            match kept.last_mut() {
                Some(l) if inside_transition(comp, &[*id], sg.0) || l.2 == sg.2 => l.1 = sg.1,
                _ => kept.push(sg),
            }
        }
        out.push((*id, kept));
    }
    out
}

/// `piece` showing `src`'s picture: `src`'s source, sync, transform and effects (new property
/// uids) on the piece's span, track, link, fades and transition; picture only.
pub fn copy_of(piece: &Layer, src: &Layer, next: &mut u64) -> Layer {
    let mut n = src.clone();
    n.id = piece.id;
    n.in_point = piece.in_point;
    n.out_point = piece.out_point;
    n.props.reassign_uids(next);
    *next += 1;
    n.switches.video = true;
    n.switches.audio = false;
    n.switches.locked = false;
    if let (Some(m), Some(pm)) = (n.clip.as_mut(), piece.clip.as_ref()) {
        m.video = pm.video;
        m.audio = None;
        m.link = pm.link;
        m.fade_in = pm.fade_in;
        m.fade_out = pm.fade_out;
        m.transition_in = pm.transition_in;
        m.own_video = None;
        m.own_audio = None;
        m.own_locked = None;
        for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
            f.audio = false;
        }
    }
    n
}

/// What [`cut_pieces`] made.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cut {
    /// Every piece of the picture track, in order.
    pub pieces: Vec<LayerId>,
    /// The pieces to show each Project item.
    pub items: Vec<(ItemId, Vec<LayerId>)>,
}

/// Split each picture-track clip of `plan` (with its linked parts, but never the `hide` clips)
/// into its pieces, each cut's tails a link group of their own; pieces assigned another clip
/// become copies of it as it is in `before` (the comp before the edit); then hide the `hide`
/// clips' pictures (unlocked ones; their sound plays on) where the picture track's clips play.
pub fn cut_pieces(c: &mut Comp, before: &Comp, plan: &[(LayerId, Pieces)], hide: &HashSet<LayerId>, next: &mut u64) -> Cut {
    let mut out = Cut::default();
    for (id, segs) in plan {
        let mut cur = *id;
        for (k, (_, _, x)) in segs.iter().enumerate() {
            let piece = cur;
            if let Some(next_seg) = segs.get(k + 1) {
                let group: Vec<LayerId> =
                    expand_links(c, &[cur]).into_iter().filter(|g| !hide.contains(g) && c.layer(*g).is_some_and(|l| !l.switches.locked)).collect();
                let tails = split_at(c, &group, next_seg.0, next);
                relink_tails(c, &tails, next);
                match tails.first() {
                    Some(t) => cur = *t,
                    None => break,
                }
            }
            match x {
                Assign::Keep => {}
                Assign::Copy(src) => {
                    let (Some(i), Some(sl)) = (c.layers.iter().position(|l| l.id == piece), before.layer(*src)) else { continue };
                    let Some(n) = c.layers.get(i).map(|l| copy_of(l, sl, next)) else { continue };
                    if let Some(slot) = c.layers.get_mut(i) {
                        *slot = n;
                    }
                }
                Assign::Item(item) => match out.items.iter_mut().find(|e| e.0 == *item) {
                    Some(e) => e.1.push(piece),
                    None => out.items.push((*item, vec![piece])),
                },
            }
            out.pieces.push(piece);
        }
    }
    // Hidden only where the picture track's clips play (split there, with their
    // linked parts): a camera that ran on past the picture track went dark there.
    let spans: Vec<(Tick, Tick)> = plan.iter().filter_map(|(id, _)| before.layer(*id)).map(|l| (l.in_point, l.out_point)).collect();
    let mut bounds: Vec<Tick> = spans.iter().flat_map(|s| [s.0, s.1]).collect();
    bounds.sort();
    bounds.dedup();
    let mut ids: Vec<LayerId> = hide.iter().copied().collect();
    ids.sort();
    let mut hidden: HashSet<LayerId> = HashSet::new();
    for id in ids {
        let mut cur = id;
        for t in &bounds {
            if !c.layer(cur).is_some_and(|l| !l.switches.locked && *t > l.in_point && *t < l.out_point) {
                continue;
            }
            let group: Vec<LayerId> =
                expand_links(c, &[cur]).into_iter().filter(|g| !out.pieces.contains(g) && c.layer(*g).is_some_and(|l| !l.switches.locked)).collect();
            let tails = split_at(c, &group, *t, next);
            relink_tails(c, &tails, next);
            hidden.insert(cur);
            match tails.first() {
                Some(x) => cur = *x,
                None => break,
            }
        }
        hidden.insert(cur);
    }
    let under = |l: &Layer| spans.iter().any(|s| s.0 <= l.in_point && l.out_point <= s.1);
    for l in c.layers.iter_mut().filter(|l| hidden.contains(&l.id) && !l.switches.locked && under(l)) {
        let Some(m) = l.clip.as_mut() else { continue };
        match m.own_video.as_mut() {
            Some(v) => *v = false,
            None => l.switches.video = false,
        }
    }
    out
}
