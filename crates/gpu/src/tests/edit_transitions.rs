//! Hollistic — every Edit-view transition kind (each direction of the ones that have one) baked
//! between two clips of a sequence, GPU vs CPU at several points of the overlap, at 8 and 32 bpc.
//! The transitions only bake Transform keys and ordinary effects (`edit_sequence::fx`), so this
//! is the whole path a transition takes in a real project. The CPU frames are also checked to
//! change across the overlap (a kind that baked nothing would agree trivially).

use effectcraft_project::build::Ids;
use effectcraft_project::edit_sequence::{self, ClipMeta, Direction, EditLayout, FadeCurve, Transition, TransitionKind};
use effectcraft_project::{BitDepth, Comp, LayerId, PropGroup};
use effectcraft_render::{Backend, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

use crate::tests::{Pattern, Scene, check, compare_at, opts};

const W: u32 = 160;
const H: u32 = 90;
/// The overlap: the earlier clip ends at B, the later one starts at A.
const A: f64 = 0.8;
const B: f64 = 1.4;

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn make(id: &str, ids: &mut Ids, size: [f64; 2]) -> Option<PropGroup> {
    let spec = effectcraft_effects::lookup(id)?;
    Some(effectcraft_effects::instantiate(spec, ids, spec.name, size))
}

/// Pattern footage on V1 at 0-1.4 s and other pattern footage at 0.8-2 s with `t` on its in edge,
/// baked as the engine bakes it.
fn scene(depth: BitDepth, t: Transition) -> (Scene, LayerId, LayerId) {
    let mut s = Scene::new(depth);
    let mut c = Comp::new(W, H, FrameRate::FPS_30, secs(2.0));
    c.edit = Some(EditLayout::default());
    *s.p.comp_mut(s.cid).unwrap() = c.clone();
    s.comp = c;
    let clip = |s: &mut Scene, a: f64, b: f64| {
        let mut l = s.footage(W, H);
        (l.start_time, l.in_point, l.out_point) = (secs(a), secs(a), secs(b));
        l.clip = Some(ClipMeta { video: Some(0), ..ClipMeta::default() });
        s.push(l)
    };
    let out = clip(&mut s, 0.0, B);
    let inc = clip(&mut s, A, 2.0);
    edit_sequence::normalise(s.p.comp_mut(s.cid).unwrap());
    let before = s.p.clone();
    s.p.comp_mut(s.cid).unwrap().layer_mut(inc).unwrap().clip.as_mut().unwrap().transition_in = Some(t);
    edit_sequence::sync_with(&before, &mut s.p, Some(&make));
    s.p.fix_next_id();
    (s, out, inc)
}

fn cpu(s: &Scene, t: f64) -> effectcraft_raster::Image {
    Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..opts() }).comp_frame_cpu(s.cid, secs(t))
}

/// Every kind with each of its directions (two for the directed ones: a sideways and an upright move).
fn cases() -> Vec<Transition> {
    let mut v = vec![];
    for kind in TransitionKind::ALL {
        let dirs: &[Direction] = if kind.directed() { &[Direction::Left, Direction::Up] } else { &[Direction::Left] };
        for &direction in dirs {
            v.push(Transition { kind, direction, curve: FadeCurve::Smooth, ..Transition::default() });
        }
    }
    // A dip through a colour bakes a Tint.
    v.push(Transition { kind: TransitionKind::DipToColour, colour: Some([1.0, 1.0, 1.0]), ..Transition::default() });
    v
}

#[test]
fn every_transition_kind_renders_on_the_gpu_as_on_the_cpu() {
    if crate::tests::gpu().is_none() {
        eprintln!("no GPU adapter: the CPU frames are checked alone");
    }
    let at: Vec<f64> = [0.0, 0.15, 0.35, 0.5, 0.65, 0.9].iter().map(|f| A + (B - A) * f).collect();
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        for t in cases() {
            let (s, out, inc) = scene(depth, t);
            let label = format!("{} {:?} {depth:?}", t.kind.id(), t.direction);
            let comp = s.p.comp(s.cid).unwrap();
            let effects = |id: LayerId| comp.layer(id).and_then(|l| l.clip.as_ref()).map_or(0, |c| c.baked_fx.len());
            let keyed = |id: LayerId| comp.layer(id).and_then(|l| l.clip.as_ref()).map_or(0, |c| c.baked.len());
            assert!(effects(out) + effects(inc) + keyed(out) + keyed(inc) > 0, "{label}: nothing baked");
            for id in [out, inc] {
                for b in comp.layer(id).and_then(|l| l.clip.as_ref()).map(|c| c.baked_fx.clone()).unwrap_or_default() {
                    assert!(crate::effects::supports(&b.effect), "{label}: {} has no GPU kernel", b.effect);
                }
            }
            if depth == BitDepth::Bpc32 {
                let mid = cpu(&s, A + (B - A) * 0.5);
                assert!(mid != cpu(&s, A - 0.1) && mid != cpu(&s, B + 0.1), "{label}: the middle shows neither clip as it is");
            }
            for &x in &at {
                check(&format!("{label} at {x:.3} s"), compare_at(&s, opts(), secs(x)), 0.0);
            }
        }
    }
}

/// Every effect a transition can bake has a GPU kernel (a transition never sends a frame to the CPU).
#[test]
fn every_transition_effect_runs_on_the_gpu() {
    for id in edit_sequence::TRANSITION_EFFECTS {
        assert!(crate::effects::supports(id), "{id}");
    }
}
