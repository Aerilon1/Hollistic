//! The audio features (Jolt, Pin Field, React to) read an *expression* Time Remap
//! through the real expression engine:
//! a `loopOut("cycle")` on a 3 min layer is read at the 10 ms step where it jumps, and its cost
//! per `audio_source` call (an ignored bench: `cargo test -p effectcraft-expr --profile gate --test it
//! audio_remap::bench -- --ignored --nocapture`).

use std::sync::Arc;
use std::time::Instant;

use effectcraft_expr::Expressions;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Expression, Footage, FootageKind, ItemId, ItemKind, LayerSource, Node, Project};
use effectcraft_render::audio_feat_host::audio_source_over;
use effectcraft_render::{EvalCtx, key_memo};
use effectcraft_time::{FrameRate, Tick};

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A comp with a 3 min audio layer "a" whose Time Remap is the ramp `0 s → 0 … 10 s → 10`
/// with the expression `loopOut("cycle")`: source time = layer time modulo 10.
fn project() -> (Project, ItemId, u64) {
    let mut p = Project::default();
    let f = Footage {
        path: "audio-remap.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: secs(600.0),
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    };
    let fid = p.add_item("a", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), secs(180.0));
    let mut a = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: fid }, (0, 0), None);
    a.out_point = secs(180.0);
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = vec![Keyframe::new(secs(0.0), Value::Scalar(0.0)), Keyframe::new(secs(10.0), Value::Scalar(10.0))];
    tr.expr = Some(Expression { text: "loopOut(\"cycle\")".into(), enabled: true });
    a.props.children.push(Node::Prop(tr));
    let id = a.id.0;
    comp.layers.push(a);
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid, id)
}

fn ctx<'a>(p: &'a Project, cid: ItemId, t: f64) -> EvalCtx<'a> {
    EvalCtx { expr: Some(&Expressions), ..EvalCtx::new(p, cid, p.comp(cid).expect("comp"), secs(t)) }
}

#[test]
fn a_loop_out_cycle_remap_on_a_3_minute_layer_reads_each_jump_within_10_ms() {
    let (p, cid, a) = project();
    // The engine's cycle wraps to the first key at every multiple of 10 s from the second on.
    for jump in [20.0, 100.0, 170.0] {
        let t = jump + 0.005;
        let src = audio_source_over(&ctx(&p, cid, t), a, [t, t]).expect("footage with sound");
        assert!(src.plays_at(t) && (src.source_time(t) - 0.005).abs() < 0.011, "after the jump at {jump}: {}", src.source_time(t));
        assert!(!src.plays_at(jump - 0.005), "the jump itself is silent at {jump}");
        assert!((src.source_time(jump - 0.5) - 9.5).abs() < 0.011, "before the jump at {jump}");
        assert!(src.heard_from(jump + 0.1).abs() < 0.011, "the run began at the jump's target");
    }
}

#[test]
#[ignore = "bench: prints the cost of an expression remap's audio_source"]
fn bench() {
    let (p, cid, a) = project();
    let t = 100.5;
    let per_call = |n: u32, mut f: Box<dyn FnMut()>| {
        let start = Instant::now();
        for _ in 0..n {
            f();
        }
        start.elapsed().as_secs_f64() * 1000.0 / f64::from(n)
    };
    // A project that isn't the live one: every call builds what it needs.
    let not_live = per_call(20, Box::new(|| drop(audio_source_over(&ctx(&p, cid, t), a, [t, t]).expect("source"))));
    // The live project: the first call after an edit builds the chunks, the rest read them.
    let live = Arc::new(p.clone());
    key_memo::advance(&live);
    let cold = per_call(1, Box::new(|| drop(audio_source_over(&ctx(&live, cid, t), a, [t, t]).expect("source"))));
    let warm = per_call(1000, Box::new(|| drop(audio_source_over(&ctx(&live, cid, t), a, [t, t]).expect("source"))));
    key_memo::clear();
    println!("expression remap audio_source: not live {not_live:.3} ms / call, live first call {cold:.3} ms, live later calls {warm:.4} ms / call");
    // A slow run (1/6 speed after a jump 5 comp s back): the first call after an
    // edit builds the grid back to the jump.
    let mut slow = p.clone();
    if let Some(Node::Prop(tr)) = slow.comp_mut(cid).and_then(|c| c.layers[0].props.children.iter_mut().find(|n| n.match_id() == "timeRemap")) {
        tr.expr = Some(Expression { text: "time < 10 ? time : 50 + (time - 10) / 6".into(), enabled: true });
    }
    let live = Arc::new(slow);
    key_memo::advance(&live);
    let t = 15.0;
    let cold = per_call(1, Box::new(|| drop(audio_source_over(&ctx(&live, cid, t), a, [t, t]).expect("source"))));
    let warm = per_call(1000, Box::new(|| drop(audio_source_over(&ctx(&live, cid, t), a, [t, t]).expect("source"))));
    let from = audio_source_over(&ctx(&live, cid, t), a, [t, t]).expect("source").heard_from(t);
    key_memo::clear();
    println!("slow remap audio_source: live first call {cold:.3} ms, later calls {warm:.4} ms / call (heard from {from})");
}

#[test]
#[ignore = "bench: prints the cost per frame of an Essential Properties instance whose Pin Field reads an expression remap"]
fn bench_override_copy() {
    // The instance renders a fresh copy of the project per frame: its
    // remap chunks were built on every frame (Pin Field travelling 60 s: ~60 chunks).
    use effectcraft_project::GroupKind;
    use effectcraft_project::essential::{self, EgControl, EgKind, EssentialGraphics};
    use effectcraft_render::{NoFootage, RenderOpts, Renderer};
    let (mut p, inner, a) = project();
    let comp = p.comp(inner).expect("comp").clone();
    let sid = p.add_item(
        "S",
        effectcraft_color::Label::Red,
        None,
        ItemKind::Solid(effectcraft_project::Solid { color: [0.0; 3], width: 64, height: 64, pixel_aspect: 1.0 }),
    );
    let mut s = build::layer(&mut p, &comp, "s", LayerSource::Solid { item: sid }, (64, 64), None);
    let spec = effectcraft_effects::find(effectcraft_effects::pinfield::ID).expect("pin field");
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    for (k, v) in [
        ("mapTo", Value::Enum(effectcraft_effects::pinfield::MAP_AUDIO_LUMA)),
        ("audioLayer", Value::Layer(Some(a))),
        ("travel", Value::Bool(true)),
        ("travelSeconds", Value::Scalar(60.0)),
    ] {
        g.prop_mut(k).expect("param").value = v;
    }
    s.props.sub_mut("effects").expect("effects").children.push(g.into());
    let op = s.props.prop("transform/opacity").expect("opacity").uid;
    let sl = s.id;
    let c = p.comp_mut(inner).expect("comp");
    c.layers.insert(0, s);
    c.essential = Some(EssentialGraphics {
        name: "T".into(),
        controls: vec![EgControl { id: 1, name: "Opacity".into(), kind: EgKind::Property { layer: sl, prop: op, links: vec![] }, as_type: None }],
    });
    let outer = Comp::new(64, 64, FrameRate::new(25, 1), secs(180.0));
    let inst = build::layer(&mut p, &outer, "inst", LayerSource::Comp { item: inner }, (64, 64), None);
    let oid = p.add_item("O", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(Comp { layers: vec![inst].into(), ..outer }.into()));
    let before = p.clone();
    essential::sync_project(&before, &mut p);
    let l = &mut p.comp_mut(oid).expect("outer").layers[0];
    let eg = l.props.sub_mut(essential::GROUP).expect("Essential Properties");
    let mut child = None;
    eg.walk_mut(&mut |pr| {
        pr.value = Value::Scalar(50.0);
        child = Some(pr.uid);
    });
    eg.kind = GroupKind::Essential { overridden: child.into_iter().collect() };
    let live = Arc::new(p);
    key_memo::advance(&live);
    let ms: Vec<f64> = (0..4)
        .map(|k| {
            let mut r = Renderer::new(&live, &NoFootage, RenderOpts::default());
            r.expr = Some(&Expressions);
            let start = Instant::now();
            drop(r.comp_frame(oid, secs(100.0 + f64::from(k) * 0.04)));
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    key_memo::clear();
    println!("override copy, Pin Field travelling 60 s over a loopOut remap: ms per frame {ms:.1?}");
}
