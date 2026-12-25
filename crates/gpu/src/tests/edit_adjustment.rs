//! Adjustment clips — an adjustment layer on a video track of a sequence (the Edit view's
//! adjustment clip): the layer stack is derived from the tracks (`edit_sequence::normalise`), so
//! its effects reach the tracks below it, for its length, and not a clip on a track above. GPU vs
//! CPU at frames under it, outside it, and after it is trimmed, moved to another track, split and
//! faded; the CPU frames are also checked for what they show.

use effectcraft_keyframe::Value;
use effectcraft_project::edit_sequence::{self, ClipMeta, EditLayout};
use effectcraft_project::{BitDepth, Comp, Layer, LayerId};
use effectcraft_render::{Backend, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

use crate::tests::{Pattern, Scene, check, compare_at, opts, set};

const W: u32 = 96;
const H: u32 = 54;

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// Put `l` on video lane `lane` over `[a, b)`.
fn on_track(mut l: Layer, lane: u16, a: f64, b: f64) -> Layer {
    (l.start_time, l.in_point, l.out_point) = (secs(a), secs(a), secs(b));
    l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
    l
}

fn comp(s: &mut Scene) -> &mut Comp {
    s.p.comp_mut(s.cid).unwrap()
}

/// Red on V1 (0-2 s), pattern footage in the top-left corner on V2 (0-2 s), the adjustment
/// (Invert) on V3 (0.5-1.5 s), a small blue solid in the middle on V4 (0-2 s). Returns the scene
/// and the adjustment layer's id.
fn sequence(depth: BitDepth) -> (Scene, LayerId) {
    let mut s = Scene::new(depth);
    let mut c = Comp::new(W, H, FrameRate::FPS_30, secs(2.0));
    c.edit = Some(EditLayout::default());
    *comp(&mut s) = c.clone();
    s.comp = c;
    let red = s.solid([1.0, 0.0, 0.0], W, H);
    s.push(on_track(red, 0, 0.0, 2.0));
    let mut pat = s.footage(40, 24);
    set(&mut pat, "transform/position", Value::Vec3([20.0, 12.0, 0.0]));
    s.push(on_track(pat, 1, 0.0, 2.0));
    let mut adj = s.solid([1.0, 1.0, 1.0], W, H);
    adj.switches.adjustment = true;
    s.effect(&mut adj, "ec.channel.invert", &[]);
    let id = adj.id;
    s.push(on_track(adj, 2, 0.5, 1.5));
    let blue = s.solid([0.0, 0.0, 1.0], 20, 12);
    s.push(on_track(blue, 3, 0.0, 2.0));
    normalise(&mut s);
    (s, id)
}

fn normalise(s: &mut Scene) {
    // Shuffle first: the order must come from the tracks alone.
    comp(s).layers.reverse();
    edit_sequence::normalise(comp(s));
}

/// The CPU frame's pixel at (x, y), rounded to 0..=255.
fn px(s: &Scene, t: f64, x: i64, y: i64) -> [u8; 3] {
    let img = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..opts() }).comp_frame_cpu(s.cid, secs(t));
    let p = img.get(x, y);
    [0, 1, 2].map(|c| (p[c].clamp(0.0, 1.0) * 255.0).round() as u8)
}

const RED: [u8; 3] = [255, 0, 0];
const CYAN: [u8; 3] = [0, 255, 255];
const BLUE: [u8; 3] = [0, 0, 255];
const YELLOW: [u8; 3] = [255, 255, 0];

/// The middle (the blue clip on V4) and a bottom-right point (only the red clip on V1).
const MID: (i64, i64) = (W as i64 / 2, H as i64 / 2);
const LOW: (i64, i64) = (W as i64 - 6, H as i64 - 6);

fn both(s: &Scene, label: &str, times: &[f64]) {
    for &t in times {
        check(&format!("{label} at {t} s"), compare_at(s, opts(), secs(t)), 0.0);
    }
}

#[test]
fn an_adjustment_clip_changes_the_tracks_below_it_on_the_gpu_as_on_the_cpu() {
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        let (mut s, adj) = sequence(depth);
        let order: Vec<LayerId> = comp(&mut s).layers.iter().map(|l| l.id).collect();
        assert_eq!(order.get(1), Some(&adj), "V4, then the adjustment on V3, then V2 and V1");
        // Under it: the red clip inverted, the blue one above it untouched; outside it: plain.
        assert_eq!(px(&s, 1.0, LOW.0, LOW.1), CYAN);
        assert_eq!(px(&s, 1.0, MID.0, MID.1), BLUE);
        assert_eq!(px(&s, 0.25, LOW.0, LOW.1), RED);
        assert_eq!(px(&s, 1.75, LOW.0, LOW.1), RED);
        both(&s, &format!("placed {depth:?}"), &[0.25, 1.0, 1.75]);

        // Trimmed to 1.9 s: 1.75 s is under it now.
        comp(&mut s).layer_mut(adj).unwrap().out_point = secs(1.9);
        assert_eq!(px(&s, 1.75, LOW.0, LOW.1), CYAN);
        both(&s, &format!("trimmed {depth:?}"), &[1.75]);

        // Moved to V5, above the blue clip: the blue clip is inverted too.
        comp(&mut s).layer_mut(adj).unwrap().clip.as_mut().unwrap().video = Some(4);
        normalise(&mut s);
        assert_eq!(comp(&mut s).layers.first().map(|l| l.id), Some(adj));
        assert_eq!(px(&s, 1.0, MID.0, MID.1), YELLOW);
        both(&s, &format!("moved {depth:?}"), &[1.0]);

        // Split at 1.2 s and the second part deleted: two parts, then one.
        let mut tail = comp(&mut s).layer(adj).unwrap().clone();
        let mut next = s.p.next_id;
        tail.id = LayerId(next);
        next += 1;
        tail.props.reassign_uids(&mut next);
        s.p.next_id = next + 1;
        tail.in_point = secs(1.2);
        comp(&mut s).layer_mut(adj).unwrap().out_point = secs(1.2);
        let tail_id = tail.id;
        comp(&mut s).layers.insert(0, tail);
        normalise(&mut s);
        assert_eq!(px(&s, 1.5, LOW.0, LOW.1), CYAN, "the second part");
        both(&s, &format!("split {depth:?}"), &[1.0, 1.5]);
        comp(&mut s).layers.retain(|l| l.id != tail_id);
        assert_eq!(px(&s, 1.5, LOW.0, LOW.1), RED);
        assert_eq!(px(&s, 1.0, LOW.0, LOW.1), CYAN);
        both(&s, &format!("split and deleted {depth:?}"), &[1.0, 1.5]);

        // Half opacity (a fade's middle): half the effect, on both.
        set(comp(&mut s).layer_mut(adj).unwrap(), "transform/opacity", Value::Scalar(50.0));
        let half = px(&s, 1.0, LOW.0, LOW.1);
        assert!((100..=160).contains(&half[0]) && (100..=160).contains(&half[1]), "{half:?}");
        both(&s, &format!("half opacity {depth:?}"), &[1.0]);
    }
}
