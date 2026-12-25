//! `frames_identity.rs`: the layer-by-layer comparison agrees with the whole-comp
//! one it replaced, and the flags are walked once per project version.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_engine::project::{Comp, Expression, ItemId, ItemKind, Layer, LayerId, LayerSource, Marker, Project, Solid, build};
use effectcraft_engine::time::{FrameRate, Tick};

use super::{ProjectFlags, comps_same_pixels, shell};
use crate::frames::{FrameImage, FrameKey, Frames};

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A 16 × 16, 4 s comp of three solids (`a` 0-1 s, `b` 1-2 s, `bg` the whole comp).
fn project() -> (Project, ItemId, [LayerId; 3]) {
    let mut p = Project::default();
    let mut c = Comp::new(16, 16, FrameRate::new(25, 1), secs(4.0));
    let mut layers = vec![];
    for (name, from, to) in [("a", 0.0, 1.0), ("b", 1.0, 2.0), ("bg", 0.0, 4.0)] {
        let item = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 8, height: 8, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &c, name, LayerSource::Solid { item }, (8, 8), None);
        l.in_point = secs(from);
        l.out_point = secs(to);
        layers.push(l);
    }
    let ids = [layers[0].id, layers[1].id, layers[2].id];
    c.layers = layers.into();
    let comp = p.add_item("Seq", Label::Sandstone, None, ItemKind::Comp(c.into()));
    (p, comp, ids)
}

/// The comparison this module replaced (the `same_pixels_but_names` on whole-comp
/// copies), the oracle.
fn whole_comp(a: &Comp, b: &Comp, markers_count: bool, names_count: bool) -> bool {
    let differ = |x: &Layer, y: &Layer| x.name != y.name || x.label != y.label || x.comment != y.comment;
    if names_count || a.layers.len() != b.layers.len() || !a.layers.iter().zip(&b.layers).any(|(x, y)| differ(x, y)) {
        return crate::frames::same_pixels(a, b, markers_count);
    }
    let mut c = a.clone();
    for (x, y) in c.layers.iter_mut().zip(&b.layers) {
        x.name.clone_from(&y.name);
        x.label = y.label;
        x.comment.clone_from(&y.comment);
    }
    crate::frames::same_pixels(&c, b, markers_count)
}

#[test]
fn the_layer_by_layer_comparison_agrees_with_the_whole_comp_one() {
    let (p, comp, _) = project();
    let base = p.comp(comp).expect("comp").clone();
    let with = |f: &dyn Fn(&mut Comp)| {
        let mut c = base.clone();
        f(&mut c);
        c
    };
    let protected = Marker { time: secs(1.0), duration: secs(0.5), protected: true, ..Marker::default() };
    let variants: Vec<(&str, Comp)> = vec![
        ("the same", base.clone()),
        ("width", with(&|c| c.width += 1)),
        ("work area", with(&|c| c.work_area = (secs(1.0), secs(2.0)))),
        ("hide shy", with(&|c| c.hide_shy = true)),
        ("a comp marker", with(&|c| c.markers.push(Marker { time: secs(1.0), ..Marker::default() }))),
        ("a protected comp marker", with(&|c| c.markers.push(protected.clone()))),
        ("captions", with(&|c| c.captions = Some(Default::default()))),
        ("edit", with(&|c| c.edit = Some(Default::default()))),
        ("a layer's name", with(&|c| c.layers[1].name = "renamed".into())),
        ("a layer's label", with(&|c| c.layers[1].label = Label::Blue)),
        ("a layer's comment", with(&|c| c.layers[2].comment = "note".into())),
        ("a layer's marker", with(&|c| c.layers[0].markers.push(Marker::default()))),
        ("a layer's markers locked", with(&|c| c.layers[0].markers_locked = true)),
        ("a layer's Shy", with(&|c| c.layers[1].switches.shy = true)),
        ("a layer's out point", with(&|c| c.layers[1].out_point = secs(3.0))),
        (
            "a name and an out point",
            with(&|c| {
                c.layers[0].name = "renamed".into();
                c.layers[2].out_point = secs(3.0);
            }),
        ),
        (
            "a layer's opacity",
            with(&|c| c.layers[2].props.prop_mut("transform/opacity").expect("opacity").expr = Some(Expression { text: "50".into(), enabled: true })),
        ),
        ("a layer removed", with(&|c| drop(c.layers.pop()))),
    ];
    for (name, v) in &variants {
        for markers_count in [false, true] {
            for names_count in [false, true] {
                for (x, y) in [(&base, v), (v, &base)] {
                    assert_eq!(
                        comps_same_pixels(x, y, markers_count, names_count),
                        whole_comp(x, y, markers_count, names_count),
                        "{name} (markers count: {markers_count}, names count: {names_count})"
                    );
                }
            }
        }
    }
    // The shells carry no layers (the copies the 10 000-caption edit made are gone).
    assert!(shell(&base).layers.is_empty());
}

/// The fields the shell leaves out are ones `Comp::same_pixels` ignores.
#[test]
fn a_shell_compares_like_the_whole_comp() {
    let (p, comp, _) = project();
    let base = p.comp(comp).expect("comp").clone();
    let mut other = base.clone();
    other.captions = Some(Default::default());
    other.edit = Some(Default::default());
    assert!(base.same_pixels(&other), "same_pixels ignores the captions and the edit layout");
    assert!(shell(&base).same_pixels(&shell(&other)));
    other.width = 32;
    assert!(!shell(&base).same_pixels(&shell(&other)));
}

#[test]
fn the_flags_are_walked_once_per_project_version_and_see_an_edit() {
    let (p, comp, [_, _, bg]) = project();
    let mut p = Arc::new(p);
    let w0 = ProjectFlags::walks();
    let f = ProjectFlags::cached(&p);
    assert_eq!(ProjectFlags::cached(&p), f);
    assert_eq!(ProjectFlags::walks() - w0, 1, "the second reading reuses the first");
    assert_eq!(f, ProjectFlags::default());
    // An edit with nobody else holding the project (`make_mut` could change it in place).
    let layer = Arc::make_mut(&mut p).comp_mut(comp).and_then(|c| c.layer_mut(bg)).expect("layer");
    layer.props.prop_mut("transform/opacity").expect("opacity").expr = Some(Expression { text: "50".into(), enabled: true });
    let g = ProjectFlags::cached(&p);
    assert!(g.expressions, "the edited version is walked again");
    assert_eq!(ProjectFlags::walks() - w0, 2);
    assert_eq!(ProjectFlags::cached(&p), g);
    assert_eq!(ProjectFlags::walks() - w0, 2);
}

fn key(content: u64, revision: u64, comp: ItemId, frame: i64) -> FrameKey {
    FrameKey { revision, content, comp: comp.0, frame, scale: 1000, view: 0, opts: 0 }
}

/// The frame after an edit walks the new version once: `Frames::identity` and the migration of
/// the cached frames (`kept_frames`) share the walk, and the old version's is remembered.
#[test]
fn an_edit_walks_the_new_project_once() {
    let (p, comp, [a, _, _]) = project();
    let f = Frames::default();
    let p1 = Arc::new(p);
    let id1 = f.content_of(&p1, 1, comp);
    {
        let mut c = f.cache.lock().expect("cache");
        for frame in 0..100 {
            c.insert(key(id1, 1, comp, frame), FrameImage::Cpu(Arc::new(egui::ColorImage::new([2, 2], vec![egui::Color32::BLACK; 4]))));
        }
    }
    let mut q = (*p1).clone();
    if let Some(l) = q.comp_mut(comp).and_then(|c| c.layer_mut(a)) {
        l.out_point = secs(0.5);
    }
    let p2 = Arc::new(q);
    let w0 = ProjectFlags::walks();
    let id2 = f.content_of(&p2, 2, comp);
    assert_ne!(id1, id2);
    assert_eq!(ProjectFlags::walks() - w0, 1, "one walk for the edit");
    assert!(f.is_cached(&key(id2, 2, comp, 80)), "the frames outside the trimmed span moved (kept_frames ran)");
    assert_eq!(f.content_of(&p2, 2, comp), id2);
    assert_eq!(ProjectFlags::walks() - w0, 1, "the same revision again: nothing walked");
}
