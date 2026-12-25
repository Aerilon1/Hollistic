//! Edit-view Wipe, Push and coloured Dip transitions (baked effects and keys).

use effectcraft_color::Label;
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::edit_sequence::{self, Direction, TransitionKind};
use effectcraft_project::{ItemKind, Layer, LayerId, PropGroup, Solid};
use effectcraft_time::Tick;
use serde_json::json;

use effectcraft_engine::Session;

const W: u32 = 64;
const H: u32 = 36;

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A 64×36 master sequence with a red solid clip `a` at 0-5 s and a blue one `b` at 5-10 s on V1.
fn session() -> (Session, LayerId, LayerId) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": W, "height": H, "frameRate": 30, "duration": 30})).unwrap();
    let solid = |s: &mut Session, color: [f32; 3]| {
        s.edit("solid", None, |p, _| Ok(p.add_item("solid", Label::Red, None, ItemKind::Solid(Solid { color, width: W, height: H, pixel_aspect: 1.0 }))))
            .unwrap()
    };
    let (red, blue) = (solid(&mut s, [1.0, 0.0, 0.0]), solid(&mut s, [0.0, 0.0, 1.0]));
    let add = |s: &mut Session, item: effectcraft_project::ItemId, time: f64| {
        LayerId(s.execute("clip.add", json!({"item": item.0, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap())
    };
    let a = add(&mut s, red, 0.0);
    let b = add(&mut s, blue, 5.0);
    (s, a, b)
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

/// The clip's effect instances of `effect`.
fn effects(s: &Session, id: LayerId, effect: &str) -> Vec<PropGroup> {
    let l = layer(s, id);
    l.props.sub("effects").map(|fx| fx.groups().filter(|g| g.match_id == effect).cloned().collect()).unwrap_or_default()
}

/// (overlap start, end) of the transition into `b`.
fn overlap(s: &Session, a: LayerId, b: LayerId) -> (Tick, Tick) {
    (layer(s, b).in_point, layer(s, a).out_point)
}

fn mid(o: (Tick, Tick)) -> Tick {
    Tick(o.0.0 + (o.1.0 - o.0.0) / 2)
}

fn frame(s: &Session, at: Tick) -> effectcraft_render::Image {
    effectcraft_render::render_frame(&s.project, s.active_comp_id().unwrap(), at, 1.0)
}

fn position(s: &Session, id: LayerId, at: Tick) -> [f64; 3] {
    let l = layer(s, id);
    l.props.prop(edit_sequence::POSITION).unwrap().value_at(l.layer_time(at)).as_vec3()
}

#[test]
fn a_wipe_adds_one_effect_and_removing_it_removes_it() {
    let (mut s, a, b) = session();
    let n = s.history.undo.len();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "wipe", "direction": "right", "length": 1.0, "curve": "linear"})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    let tr = layer(&s, b).clip.unwrap().transition_in.unwrap();
    assert_eq!((tr.kind, tr.direction), (TransitionKind::Wipe, Direction::Right));
    let wipes = effects(&s, b, edit_sequence::LINEAR_WIPE);
    assert_eq!(wipes.len(), 1, "one Linear Wipe");
    assert!(effects(&s, a, edit_sequence::LINEAR_WIPE).is_empty(), "only on the incoming clip");
    let w = &wipes[0];
    assert_eq!(w.prop("angle").map(|p| p.value.clone()), Some(KV::Scalar(270.0)));
    let keys: Vec<(Tick, KV)> = w.prop("completion").unwrap().keys.iter().map(|k| (k.time, k.value.clone())).collect();
    let (o0, o1) = overlap(&s, a, b);
    let lb = layer(&s, b);
    assert_eq!(keys, vec![(lb.layer_time(o0), KV::Scalar(100.0)), (lb.layer_time(o1), KV::Scalar(0.0))]);
    // Both pictures stay opaque: no Opacity keys.
    assert!(lb.props.prop(edit_sequence::OPACITY).unwrap().keys.is_empty() && layer(&s, a).props.prop(edit_sequence::OPACITY).unwrap().keys.is_empty());
    // A longer transition moves the keys; still one instance.
    s.execute("clip.transition", json!({"layer": b.0, "length": 2.0})).unwrap();
    let wipes = effects(&s, b, edit_sequence::LINEAR_WIPE);
    assert_eq!(wipes.len(), 1);
    let (o0, o1) = overlap(&s, a, b);
    assert_eq!(o1 - o0, t(2.0));
    let lb = layer(&s, b);
    assert_eq!(wipes[0].prop("completion").unwrap().keys.iter().map(|k| k.time).collect::<Vec<_>>(), vec![lb.layer_time(o0), lb.layer_time(o1)]);
    // Another kind takes it away, and so does removing the transition.
    s.execute("clip.transition", json!({"layer": b.0, "kind": "dissolve"})).unwrap();
    assert!(effects(&s, b, edit_sequence::LINEAR_WIPE).is_empty());
    assert!(layer(&s, b).clip.unwrap().baked_fx.is_empty());
    s.execute("clip.transition", json!({"layer": b.0, "kind": "wipe"})).unwrap();
    assert_eq!(effects(&s, b, edit_sequence::LINEAR_WIPE).len(), 1);
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert!(effects(&s, b, edit_sequence::LINEAR_WIPE).is_empty());
    // Undo brings it back.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(effects(&s, b, edit_sequence::LINEAR_WIPE).len(), 1);
}

#[test]
fn a_user_edited_wipe_effect_stays() {
    let (mut s, a, b) = session();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "wipe", "length": 1.0})).unwrap();
    let uid = effects(&s, b, edit_sequence::LINEAR_WIPE)[0].uid;
    let cid = s.active_comp_id().unwrap();
    s.edit("feather", None, |p, _| {
        if let Some(pr) = p.comp_mut(cid).and_then(|c| c.layer_mut(b)).and_then(|l| l.props.prop_mut(&format!("effects/@{uid}/feather"))) {
            pr.value = KV::Scalar(12.0);
        }
        Ok(())
    })
    .unwrap();
    let before = effects(&s, b, edit_sequence::LINEAR_WIPE)[0].clone();
    // A re-bake (a longer transition) leaves it as the user left it and adds no second one.
    s.execute("clip.transition", json!({"layer": b.0, "length": 2.0})).unwrap();
    let wipes = effects(&s, b, edit_sequence::LINEAR_WIPE);
    assert_eq!(wipes, vec![before], "untouched");
    let _ = a;
    // Removing the transition keeps it too: it's the user's effect now.
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert_eq!(effects(&s, b, edit_sequence::LINEAR_WIPE).len(), 1);
    assert!(layer(&s, b).clip.unwrap().baked_fx.is_empty());
}

/// Render (CPU): at the middle of a Wipe Left the left half is the outgoing clip and the right
/// half the incoming one, split within one pixel column of the centre.
#[test]
fn a_wipe_left_splits_the_frame_at_its_middle() {
    let (mut s, a, b) = session();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "wipe", "direction": "left", "length": 1.0})).unwrap();
    let img = frame(&s, mid(overlap(&s, a, b)));
    let y = H / 2;
    let px = |x: u32| img.data[(y * img.width + x) as usize];
    let red = |p: [f32; 4]| p[0] > 0.9 && p[2] < 0.1;
    let blue = |p: [f32; 4]| p[2] > 0.9 && p[0] < 0.1;
    let c = W / 2;
    assert!((0..c - 1).all(|x| red(px(x))), "left half outgoing: {:?}", (0..W).map(px).collect::<Vec<_>>());
    assert!((c + 1..W).all(|x| blue(px(x))), "right half incoming: {:?}", (0..W).map(px).collect::<Vec<_>>());
    // Wipe Down: top half incoming.
    s.execute("clip.transition", json!({"layer": b.0, "direction": "down"})).unwrap();
    let img = frame(&s, mid(overlap(&s, a, b)));
    let px = |y: u32| img.data[(y * img.width + W / 2) as usize];
    assert!((0..H / 2 - 1).all(|y| blue(px(y))) && (H / 2 + 1..H).all(|y| red(px(y))), "{:?}", (0..H).map(px).collect::<Vec<_>>());
}

#[test]
fn push_moves_both_clips_by_one_frame_width() {
    let (mut s, a, b) = session();
    let p0 = position(&s, a, t(0.0));
    s.execute("clip.transition", json!({"layer": b.0, "kind": "push", "direction": "left", "length": 1.0})).unwrap();
    let (o0, o1) = overlap(&s, a, b);
    let w = W as f64;
    assert_eq!(position(&s, a, o0), p0);
    assert_eq!(position(&s, a, o1), [p0[0] - w, p0[1], p0[2]]);
    assert_eq!(position(&s, b, o0), [p0[0] + w, p0[1], p0[2]]);
    assert_eq!(position(&s, b, o1), p0);
    // Both stay opaque, and the middle of the frame is half of each.
    assert!(layer(&s, b).props.prop(edit_sequence::OPACITY).unwrap().keys.is_empty());
    assert_eq!(layer(&s, b).clip.unwrap().baked.iter().filter(|k| k.path == edit_sequence::POSITION).count(), 2);
    // Up moves along the height.
    s.execute("clip.transition", json!({"layer": b.0, "direction": "up"})).unwrap();
    assert_eq!(position(&s, b, o0), [p0[0], p0[1] + H as f64, p0[2]]);
    assert_eq!(position(&s, a, o1), [p0[0], p0[1] - H as f64, p0[2]]);
    // Trimming the incoming clip's in point moves the keys with the overlap.
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "in", "delta": 0.5})).unwrap();
    let (n0, n1) = overlap(&s, a, b);
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some(), "still a push");
    assert_eq!((n0, n1), (o0 + t(0.5), o1));
    assert_eq!(position(&s, b, n0), [p0[0], p0[1] + H as f64, p0[2]]);
    assert_eq!(position(&s, a, n0), p0, "the outgoing clip starts moving at the new overlap");
    // Removing it leaves no Position keys.
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert!(layer(&s, a).props.prop(edit_sequence::POSITION).unwrap().keys.is_empty());
    assert!(layer(&s, b).props.prop(edit_sequence::POSITION).unwrap().keys.is_empty());
}

#[test]
fn a_hand_position_key_wins() {
    let (mut s, a, b) = session();
    let p0 = position(&s, a, t(0.0));
    s.execute("clip.transition", json!({"layer": b.0, "length": 1.0})).unwrap();
    let (o0, o1) = overlap(&s, a, b);
    // A Position key of b's own inside the overlap.
    let cid = s.active_comp_id().unwrap();
    s.edit("key", None, |p, _| {
        if let Some(l) = p.comp_mut(cid).and_then(|c| c.layer_mut(b)) {
            let at = l.layer_time(mid((o0, o1)));
            if let Some(pr) = l.props.prop_mut(edit_sequence::POSITION) {
                pr.keys.push(Keyframe::new(at, KV::Vec3([10.0, 10.0, 0.0])));
            }
        }
        Ok(())
    })
    .unwrap();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "push"})).unwrap();
    let lb = layer(&s, b);
    assert_eq!(lb.props.prop(edit_sequence::POSITION).unwrap().keys.len(), 1, "b keeps only its own key");
    assert!(!lb.clip.as_ref().unwrap().baked.iter().any(|k| k.path == edit_sequence::POSITION));
    assert_eq!(position(&s, a, o1), [p0[0] - W as f64, p0[1], p0[2]], "a still moves");
    let comp = s.active_comp().unwrap();
    let bi = comp.layers.iter().position(|l| l.id == b).unwrap();
    assert!(edit_sequence::push_warning(comp, bi), "the transition says so");
    let ai = comp.layers.iter().position(|l| l.id == a).unwrap();
    assert!(!edit_sequence::push_warning(comp, ai));
}

/// Render: at the middle of a dip through a colour the frame is that colour, whatever the
/// background; just before and after it, the clips show through.
#[test]
fn a_dip_through_a_colour_is_the_colour_at_its_middle() {
    let (mut s, a, b) = session();
    let cid = s.active_comp_id().unwrap();
    s.edit("bg", None, |p, _| {
        if let Some(c) = p.comp_mut(cid) {
            c.background = [0.5, 0.0, 0.5];
        }
        Ok(())
    })
    .unwrap();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "dip", "colour": [0.2, 0.8, 0.4], "length": 1.0})).unwrap();
    assert_eq!(effects(&s, b, edit_sequence::FILL).len(), 1);
    let o = overlap(&s, a, b);
    for (x, y) in [(0, 0), (W / 2, H / 2), (W - 1, H - 1)] {
        let img = frame(&s, mid(o));
        let p = img.data[(y * img.width + x) as usize];
        for (got, want) in p.iter().zip([0.2f32, 0.8, 0.4]) {
            assert!((got - want).abs() <= 1.0 / 255.0, "{p:?} at {x},{y}");
        }
    }
    let start = frame(&s, o.0);
    assert!(start.data[0][0] > 0.95, "the outgoing clip at the start: {:?}", start.data[0]);
    let end = frame(&s, o.1);
    assert!(end.data[0][2] > 0.95, "the incoming clip at the end: {:?}", end.data[0]);
    // White, through the command's name; back to the background removes the Fill.
    s.execute("clip.transition", json!({"layer": b.0, "colour": "white"})).unwrap();
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.unwrap().colour, Some([1.0; 3]));
    s.execute("clip.transition", json!({"layer": b.0, "colour": "background"})).unwrap();
    assert!(effects(&s, b, edit_sequence::FILL).is_empty());
}

// ---------------------------------------------------------------- Fill Gap, Extend Precomp

/// A sequence with an inner comp "Inner" (4 s, a red solid) placed at 0 s and `b` (blue) at 6 s.
fn gap_session() -> (Session, LayerId, LayerId, u64) {
    let (mut s, a, b) = session();
    let master = s.active_comp_id().unwrap().0;
    let inner = s.execute("comp.new", json!({"name": "Inner", "width": W, "height": H, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": inner})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#ff0000"})).unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    s.execute("clip.delete", json!({"layers": [a.0], "ripple": false})).unwrap();
    s.execute("clip.move", json!({"layers": [b.0], "delta": 1.0})).unwrap();
    let pc = LayerId(s.execute("clip.add", json!({"item": inner, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    (s, pc, b, inner)
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = layer(s, id);
    (l.in_point, l.out_point)
}

#[test]
fn fill_gap_with_solid_spans_the_gap() {
    let (mut s, pc, b, _) = gap_session();
    assert_eq!((span(&s, pc), span(&s, b)), ((t(0.0), t(4.0)), (t(6.0), t(11.0))));
    let n = s.history.undo.len();
    let r = s.execute("clip.fillGap", json!({"lane": 0, "time": 5.0, "with": "solid"})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    let id = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, id), (t(4.0), t(6.0)));
    assert_eq!(layer(&s, id).clip.unwrap().video, Some(0));
    assert_eq!(span(&s, b), (t(6.0), t(11.0)), "nothing moved");
    let px = frame(&s, t(5.0)).data[0];
    assert!(px[0] < 0.01 && px[1] < 0.01 && px[2] < 0.01 && px[3] > 0.99, "black: {px:?}");
    // A second fill reuses the black solid; no gap left there now.
    assert!(s.execute("clip.fillGap", json!({"lane": 0, "time": 5.0})).is_err());
}

#[test]
fn fill_gap_with_freeze_holds_the_previous_frame() {
    let (mut s, pc, b, _) = gap_session();
    let n = s.history.undo.len();
    s.execute("clip.fillGap", json!({"lane": 0, "time": 5.0, "with": "freeze"})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    assert_eq!(span(&s, pc), (t(0.0), t(6.0)), "the precomp clip runs to the next clip");
    assert_eq!(span(&s, b), (t(6.0), t(11.0)));
    assert!(layer(&s, pc).props.get("timeRemap").is_some_and(|p| !p.keys.is_empty()), "held through Time Remap");
    let px = frame(&s, t(5.5)).data[0];
    assert!(px[0] > 0.99 && px[2] < 0.01, "the last frame held: {px:?}");
    // No clip before a gap: only the solid.
    s.execute("clip.move", json!({"layers": [pc.0], "delta": 20.0, "resolve": true})).unwrap();
    assert!(s.execute("clip.fillGap", json!({"lane": 0, "time": 1.0, "with": "freeze"})).is_err());
    s.execute("clip.fillGap", json!({"lane": 0, "time": 1.0, "with": "solid"})).unwrap();
}

#[test]
fn fill_gap_refuses_a_locked_track() {
    let (mut s, _, _, _) = gap_session();
    s.execute("tracks.set", json!({"index": 0, "locked": true})).unwrap();
    let e = s.execute("clip.fillGap", json!({"lane": 0, "time": 5.0})).unwrap_err();
    assert!(e.to_string().contains("locked"), "{e}");
}

#[test]
fn extend_precomp_lets_the_clip_trim_out_past_its_old_end() {
    let (mut s, pc, b, inner) = gap_session();
    s.execute("clip.delete", json!({"layers": [b.0], "ripple": false})).unwrap();
    s.execute("layer.select", json!({"layers": [pc.0]})).unwrap();
    s.execute("clip.trim", json!({"layers": [pc.0], "edge": "out", "delta": 2.0})).unwrap();
    assert_eq!(span(&s, pc).1, t(4.0), "held at the inner comp's end");
    let n = s.history.undo.len();
    s.execute("clip.extendPrecomp", json!({"layer": pc.0})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1);
    let seq_end = s.active_comp().unwrap().duration;
    assert_eq!(s.project.comp(effectcraft_project::ItemId(inner)).unwrap().duration, seq_end, "to the end of the sequence");
    s.execute("clip.trim", json!({"layers": [pc.0], "edge": "out", "delta": 2.0})).unwrap();
    assert_eq!(span(&s, pc).1, t(6.0));
    s.execute("clip.extendPrecomp", json!({"layer": pc.0, "seconds": 1.5})).unwrap();
    assert_eq!(s.project.comp(effectcraft_project::ItemId(inner)).unwrap().duration, seq_end + t(1.5));
}

#[test]
fn extend_precomp_refuses_a_clip_that_is_no_precomp() {
    let (mut s, _, b, _) = gap_session();
    let e = s.execute("clip.extendPrecomp", json!({"layer": b.0})).unwrap_err();
    assert!(e.to_string().contains("not a precomp"), "{e}");
}

/// Each pixel of the middle row: 'r' (the outgoing red clip), 'b' (the incoming blue one) or '?'.
fn middle_row(img: &effectcraft_render::Image) -> String {
    let y = img.height / 2;
    (0..img.width)
        .map(|x| match img.data[(y * img.width + x) as usize] {
            p if p[0] > 0.9 && p[2] < 0.1 => 'r',
            p if p[2] > 0.9 && p[0] < 0.1 => 'b',
            _ => '?',
        })
        .collect()
}

/// A Wipe and a Push into a reversed, slowed or sped-up clip run over the overlap as on a plain
/// one (their keys are in the clip's layer time, mirrored for a reversed clip).
#[test]
fn wipes_and_pushes_into_retimed_clips_match_plain_ones() {
    let half = |c: char, o: char| format!("{}{}", c.to_string().repeat(W as usize / 2), o.to_string().repeat(W as usize / 2));
    for op in [json!({"op": "reverse"}), json!({"percent": 50.0}), json!({"percent": 200.0})] {
        let (mut s, a, b) = session();
        let mut q = op.clone();
        q["layers"] = json!([b.0]);
        s.execute("layer.timeStretch", q).unwrap();
        s.execute("clip.transition", json!({"layer": b.0, "kind": "wipe", "direction": "left", "length": 1.0, "curve": "linear"})).unwrap();
        let o = overlap(&s, a, b);
        assert_eq!(middle_row(&frame(&s, mid(o))), half('r', 'b'), "{op}: the middle splits the frame");
        assert_eq!(middle_row(&frame(&s, o.0)), "r".repeat(W as usize), "{op}: the start is all outgoing");
        s.execute("clip.transition", json!({"layer": b.0, "kind": "push"})).unwrap();
        let p0 = position(&s, a, t(0.0));
        assert_eq!((position(&s, b, o.0), position(&s, b, o.1)), ([p0[0] + W as f64, p0[1], p0[2]], p0), "{op}");
    }
}

/// A project saved before the merge has its coloured Dip baked as a Fill (Opacity
/// keyed 100 → 0). Upstream's Fill now makes its Opacity the layer's alpha, so the incoming clip
/// went transparent where the Fill faded out. Opening it re-bakes the Dip as a Tint: the clip
/// shows again, the colour stays at the middle.
#[test]
fn a_dip_saved_as_a_fill_opens_as_a_tint() {
    let (mut s, a, b) = session();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "dip", "colour": [0.2, 0.8, 0.4], "length": 1.0})).unwrap();
    let o = overlap(&s, a, b);
    // The pre-merge shape: the Tint the bake wrote becomes the Fill it wrote then (straight into
    // the project: an edit would re-bake it).
    let cid = s.active_comp_id().unwrap();
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        let c = p.comp_mut(cid).unwrap();
        let l = c.layer_mut(b).unwrap();
        let fx = l.props.sub_mut("effects").unwrap();
        let at = fx.children.iter().position(|n| matches!(n, effectcraft_project::Node::Group(g) if g.match_id == edit_sequence::FILL)).unwrap();
        let effectcraft_project::Node::Group(tint) = fx.children.remove(at) else { unreachable!() };
        let mut next = 90_000;
        let spec = effectcraft_engine::effects::find("ec.generate.fill").unwrap();
        let mut fill = effectcraft_engine::effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), "Fill", [W as f64, H as f64]);
        fill.prop_mut("color").unwrap().value = KV::Color([0.2, 0.8, 0.4, 1.0]);
        let amount = tint.prop("amount").unwrap();
        let opacity = fill.prop_mut("opacity").unwrap();
        opacity.value = amount.value.clone();
        opacity.keys = amount.keys.clone();
        let baked = edit_sequence::BakedFx { uid: fill.uid, effect: "ec.generate.fill".into(), sum: edit_sequence::fingerprint(&fill) };
        fx.children.push(effectcraft_project::Node::Group(fill));
        l.clip.as_mut().unwrap().baked_fx = vec![baked];
    }
    // After the dip the Fill stays at 0 %: upstream's Fill makes the whole clip transparent.
    let late = o.1 + t(1.0);
    assert!(frame(&s, late).data[0][2] < 0.5, "the old Fill hides the incoming clip (else this test shows nothing): {:?}", frame(&s, late).data[0]);
    let dir = std::env::temp_dir().join(format!("ec-dip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("old-dip.ecproj");
    s.execute("file.save", json!({"path": path.to_string_lossy()})).unwrap();
    let mut s = Session::default();
    s.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(effects(&s, b, "ec.generate.fill").is_empty(), "the bake's Fill went");
    assert_eq!(effects(&s, b, edit_sequence::FILL).len(), 1, "a Tint took its place");
    assert_eq!(layer(&s, b).clip.unwrap().baked_fx.iter().map(|f| f.effect.as_str()).collect::<Vec<_>>(), [edit_sequence::FILL]);
    let img = frame(&s, late);
    assert!(img.data[0][2] > 0.5, "the incoming clip shows again: {:?}", img.data[0]);
    let img = frame(&s, mid(o));
    for (got, want) in img.data[0].iter().zip([0.2f32, 0.8, 0.4]) {
        assert!((got - want).abs() <= 1.0 / 255.0, "the colour at the middle: {:?}", img.data[0]);
    }
}

/// Hollistic: every kind (each direction of the directed ones) goes on through `clip.transition`
/// in one undo step, saves and reopens as itself with the same baked keys and effects and the same
/// frame, changes to another kind leaving nothing of itself behind, and goes away with Remove.
#[test]
fn every_transition_kind_applies_saves_reopens_and_removes() {
    let dir = std::env::temp_dir().join(format!("ec-l6-kinds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let no_keys = |s: &Session, label: &str| {
        for l in s.active_comp().unwrap().layers.iter() {
            let c = l.clip.as_ref().unwrap();
            assert!(c.baked_fx.is_empty(), "{label}: effects left on {}", l.name);
            for p in [edit_sequence::SCALE, edit_sequence::ROTATION, edit_sequence::POSITION] {
                assert!(l.props.prop(p).unwrap().keys.is_empty(), "{label}: {p} keys left on {}", l.name);
            }
        }
    };
    for kind in TransitionKind::ALL {
        let dirs: Vec<Direction> = if kind.directed() { Direction::ALL.to_vec() } else { vec![Direction::Left] };
        for direction in dirs {
            let (mut s, a, b) = session();
            let n = s.history.undo.len();
            let mut q = json!({"layer": b.0, "kind": kind.id(), "length": 1.0});
            if kind.directed() {
                q["direction"] = json!(direction.id());
            }
            let label = format!("{} {}", kind.id(), direction.id());
            s.execute("clip.transition", q).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(s.history.undo.len(), n + 1, "{label}: one undo step");
            let tr = layer(&s, b).clip.unwrap().transition_in.unwrap();
            assert_eq!((tr.kind, tr.direction), (kind, direction), "{label}");
            let o = overlap(&s, a, b);
            let before = (frame(&s, mid(o)), layer(&s, a), layer(&s, b));
            let path = dir.join(format!("{}-{}.ecproj", kind.id(), direction.id()));
            s.execute("file.save", json!({"path": path.to_string_lossy()})).unwrap();
            let mut r = Session::default();
            r.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
            assert_eq!(layer(&r, b).clip, before.2.clip, "{label}: the clip reopens as it was saved");
            assert_eq!((layer(&r, a).props, layer(&r, b).props), (before.1.props, before.2.props), "{label}: the same keys and effects");
            assert_eq!(frame(&r, mid(o)).data, before.0.data, "{label}: the same picture");
            // Another kind takes it all away (a dissolve bakes only Opacity); so does Remove.
            r.execute("clip.transition", json!({"layer": b.0, "kind": "dissolve"})).unwrap();
            no_keys(&r, &label);
            s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
            assert!(layer(&s, b).clip.unwrap().transition_in.is_none());
            no_keys(&s, &label);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hollistic: a kind the command doesn't know is refused with the list of kinds.
#[test]
fn an_unknown_kind_lists_the_kinds() {
    let (mut s, _, b) = session();
    let e = s.execute("clip.transition", json!({"layer": b.0, "kind": "teleport"})).unwrap_err().to_string();
    assert!(e.contains("zoomIn") && e.contains("ripple") && e.contains("dissolve"), "{e}");
    // A label works as well as an id.
    s.execute("clip.transition", json!({"layer": b.0, "kind": "Whip Pan", "direction": "up"})).unwrap();
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.unwrap().kind, TransitionKind::WhipPan);
}

/// Hollistic: the effects the new kinds bake do what they say on the CPU frame: a Circle Open
/// shows the incoming clip in the middle and the outgoing one in the corners half way (a Circle
/// Close the other way round); a Split Sideways the incoming clip in a band down the middle; a
/// Light Flash is brighter than the clip before its cut.
#[test]
fn circle_split_and_flash_show_what_they_say() {
    let red = |p: [f32; 4]| p[0] > 0.9 && p[2] < 0.1;
    let blue = |p: [f32; 4]| p[2] > 0.9 && p[0] < 0.1;
    let px = |img: &effectcraft_render::Image, x: u32, y: u32| img.data[(y * img.width + x) as usize];
    let (mut s, a, b) = session();
    s.execute("clip.transition", json!({"layer": b.0, "kind": "irisIn", "length": 1.0, "curve": "linear"})).unwrap();
    let o = overlap(&s, a, b);
    let img = frame(&s, mid(o));
    assert!(blue(px(&img, W / 2, H / 2)) && red(px(&img, 0, 0)) && red(px(&img, W - 1, H - 1)), "{}", middle_row(&img));
    s.execute("clip.transition", json!({"layer": b.0, "kind": "irisOut"})).unwrap();
    let img = frame(&s, mid(o));
    assert!(red(px(&img, W / 2, H / 2)) && blue(px(&img, 0, 0)), "circle close: {}", middle_row(&img));
    s.execute("clip.transition", json!({"layer": b.0, "kind": "splitHorizontal"})).unwrap();
    let img = frame(&s, mid(o));
    assert!(blue(px(&img, W / 2, H / 2)) && red(px(&img, 1, H / 2)) && red(px(&img, W - 2, H / 2)), "{}", middle_row(&img));
    s.execute("clip.transition", json!({"layer": b.0, "kind": "flash"})).unwrap();
    let p = px(&frame(&s, o.0 + t(0.4)), W / 2, H / 2);
    assert!(p[0] > 0.9 && p[1] > 0.5 && p[2] > 0.5, "brighter than the red clip: {p:?}");
    // After the transition the incoming clip is itself again.
    assert!(blue(px(&frame(&s, o.1 + t(0.2)), W / 2, H / 2)));
}
