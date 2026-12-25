//! Neural flows through the AI frame engine slot (`flow_host::neural_pair`): a
//! mock engine counts its `flow` calls.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_effects::flow_lib::{self, Backend, PairId};
use effectcraft_effects::flow_retime::classic::PairFrames;
use effectcraft_flow::FlowField;

use super::neural_pair;
use crate::Image;
use crate::ai::{FrameInterpolator, NeuralFlow};

/// Frames of one source (`source`, RAM only), any index, 64 × 36.
struct Frames {
    source: u64,
}

impl PairFrames for Frames {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, None)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        (k >= 0).then(|| Arc::new(Image::filled(64, 36, [0.1 * (k % 8) as f32, 0.5, 0.25, 1.0])))
    }
}

/// An AI frame engine whose flow model is `id` (`None`: none) and whose flow is (1.5, -0.5)
/// everywhere (`wrong`: a field of the wrong size).
struct Mock {
    id: Option<u64>,
    wrong: bool,
    calls: AtomicUsize,
    /// The frame ids of each request.
    seen: std::sync::Mutex<Vec<[u64; 2]>>,
}

impl Mock {
    fn new(id: Option<u64>) -> Arc<Mock> {
        Arc::new(Mock { id, wrong: false, calls: AtomicUsize::new(0), seen: Default::default() })
    }
}

impl FrameInterpolator for Mock {
    fn fingerprint(&self) -> u64 {
        1
    }
    fn interpolate(&self, _: u64, _: &Image, _: &Image, _: f32) -> Option<Image> {
        None
    }
    fn flow(&self, ids: [u64; 2], a: &Image, _: &Image) -> Option<NeuralFlow> {
        self.seen.lock().unwrap().push(ids);
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (w, h) = (a.width as usize + usize::from(self.wrong), a.height as usize);
        let mut field = FlowField::zero(w, h);
        field.fw.iter_mut().for_each(|v| *v = [1.5, -0.5]);
        Some(NeuralFlow { field, metric: [vec![0.0; w * h], vec![0.0; w * h]], model: "gmfss-union-flow-fp32".into() })
    }
    fn flow_identity(&self) -> Option<u64> {
        self.id
    }
}

fn ip(m: &Arc<Mock>) -> Option<Arc<dyn FrameInterpolator>> {
    Some(m.clone() as Arc<dyn FrameInterpolator>)
}

/// A pair is asked of the engine once, then served from the flow cache (in either order, and
/// under `Backend::Neural` with the model's identity); another flow model is another entry.
#[test]
fn a_neural_flow_is_requested_once_per_pair() {
    // Flow computations bump `flow_lib::computed()`, which `tests_depth_flow` counts: one test
    // at a time (it failed in the full suite).
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let src = Frames { source: 0x1230_0001 };
    let m = Mock::new(Some(77));
    let (pf, swapped) = neural_pair(&src, 3, 4, ip(&m), &|_| 0).unwrap();
    assert!(!swapped);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    assert_eq!((pf.field.w, pf.field.h), (64, 36), "the working size of a 64 × 36 frame");
    assert_eq!(pf.field.fw[10], [1.5, -0.5]);
    let (again, _) = neural_pair(&src, 3, 4, ip(&m), &|_| 0).unwrap();
    assert!(Arc::ptr_eq(&pf, &again));
    let (rev, swapped) = neural_pair(&src, 4, 3, ip(&m), &|_| 0).unwrap();
    assert!(swapped && Arc::ptr_eq(&pf, &rev), "reverse play reads the same entry");
    assert_eq!(m.calls.load(Ordering::SeqCst), 1, "served from the cache");
    let key = flow_lib::pair_key(src.source, 3, 4, &flow_lib::neural_req(77, None), Backend::Neural);
    assert!(flow_lib::lookup(key, false).is_some_and(|f| Arc::ptr_eq(&f, &pf)));
    assert!(flow_lib::lookup(flow_lib::pair_key(src.source, 3, 4, &flow_lib::neural_req(77, None), Backend::Gpu), false).is_none());
    // Another flow model (or the same model's files replaced): computed again.
    let other = Mock::new(Some(78));
    neural_pair(&src, 3, 4, ip(&other), &|_| 0).unwrap();
    assert_eq!(other.calls.load(Ordering::SeqCst), 1);
}

/// No AI frame engine, or one without a flow model: no neural flow, never an error; a failed or
/// malformed answer isn't cached (the pair is asked again).
#[test]
fn no_engine_or_no_flow_model_means_none() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let src = Frames { source: 0x1230_0002 };
    assert!(neural_pair(&src, 1, 2, None, &|_| 0).is_none());
    let none = Mock::new(None);
    assert!(neural_pair(&src, 1, 2, ip(&none), &|_| 0).is_none());
    assert_eq!(none.calls.load(Ordering::SeqCst), 0);
    let wrong = Arc::new(Mock { id: Some(5), wrong: true, calls: AtomicUsize::new(0), seen: Default::default() });
    assert!(neural_pair(&src, 1, 2, ip(&wrong), &|_| 0).is_none());
    assert!(neural_pair(&src, 1, 2, ip(&wrong), &|_| 0).is_none());
    assert_eq!(wrong.calls.load(Ordering::SeqCst), 2);
    assert!(neural_pair(&src, -1, 2, ip(&Mock::new(Some(5))), &|_| 0).is_none(), "no source pixels");
}

/// The engine is asked with the AI frame ids of the drawings, in the frames' order
/// (the cache's key order: the lower drawing first, whichever way the pair is asked).
#[test]
fn the_engine_is_asked_with_the_drawings_frame_ids_in_key_order() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let src = Frames { source: 0x2100_0001 };
    let m = Mock::new(Some(77));
    let ids = |k: i64| 1000 + k as u64;
    neural_pair(&src, 3, 4, ip(&m), &ids).unwrap();
    let (_, swapped) = neural_pair(&src, 6, 5, ip(&m), &ids).unwrap();
    assert!(swapped);
    assert_eq!(*m.seen.lock().unwrap(), [[1003, 1004], [1005, 1006]]);
}
