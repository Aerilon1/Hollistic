//! ONNX Runtime on CUDA and int64 index tensors past 2^24 elements.
//!
//! The earlier review found ONNX Runtime 1.28's CUDA provider leaving the last row of Sidon's encoder
//! wrong (garbage that changes run to run) once an `L × L` int64 index tensor of its relative-position
//! term passed 2^24 elements (`L > 4096`, `L % 8 == 1`); the CPU was right. The export now builds
//! those indices in four row blocks (`59b447e0`). This module audits every installed ONNX graph the
//! worker runs: [`audit_index_tensors`] runs each one with ONNX Runtime's profiler at the largest
//! input the worker gives it and lists every node with an int64 tensor past 2^24 elements; the graphs
//! it lists are run on CUDA against the CPU.
//!
//! Everything here is `--ignored`: it needs the runtime folder, the models folder and (for the
//! comparisons) a CUDA build and GPU.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor, TensorElementType};

/// The element count past which the CUDA provider went wrong (2^24).
pub const LIMIT: u64 = 1 << 24;

/// One graph input: name, element type, dims (`-1` = dynamic).
#[derive(Debug, Clone)]
struct In {
    name: String,
    ty: TensorElementType,
    dims: Vec<i64>,
}

/// A session on CUDA (`cuda`) or the CPU, profiled into `profile` when given.
fn session(path: &Path, cuda: bool, profile: Option<&Path>) -> Session {
    let mut b = Session::builder().unwrap().with_optimization_level(GraphOptimizationLevel::All).unwrap().with_no_environment_execution_providers().unwrap();
    b = b.with_execution_providers(providers(cuda)).unwrap();
    if let Some(p) = profile {
        b = b.with_profiling(p).unwrap();
    }
    b.commit_from_file(path).unwrap()
}

#[cfg(feature = "cuda")]
fn providers(cuda: bool) -> Vec<ort::ep::ExecutionProviderDispatch> {
    let mut v = vec![];
    if cuda {
        v.push(ort::ep::CUDA::default().with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested).with_tf32(false).build().error_on_failure());
    }
    v.push(ort::ep::CPU::default().build());
    v
}

#[cfg(not(feature = "cuda"))]
fn providers(_cuda: bool) -> Vec<ort::ep::ExecutionProviderDispatch> {
    vec![ort::ep::CPU::default().build()]
}

fn inputs_of(s: &Session) -> Vec<In> {
    s.inputs()
        .iter()
        .map(|i| In {
            name: i.name().to_string(),
            ty: i.dtype().tensor_type().unwrap_or(TensorElementType::Float32),
            dims: i.dtype().tensor_shape().map(|s| s.iter().copied().collect()).unwrap_or_default(),
        })
        .collect()
}

/// Every `.onnx` file under `dir`.
fn onnx_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            onnx_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "onnx") {
            out.push(p);
        }
    }
}

/// The installed graphs: everything under the models folder and the frame weights folder.
fn installed() -> Vec<PathBuf> {
    let mut v = vec![];
    for d in [crate::testutil::models_dir(), crate::vision::tests::runtime_path("frameWeightsDir")].into_iter().flatten() {
        onnx_files(&d, &mut v);
    }
    v.sort();
    v.dedup();
    v
}

/// The inputs of every installed graph (name, type, dims), to choose the audit's sizes.
#[test]
#[ignore = "needs the AI runtime and the models folder"]
fn list_graph_inputs() {
    let Some(_e) = crate::vision::tests::ort_engine() else { return };
    for p in installed() {
        let s = Session::builder()
            .unwrap()
            .with_optimization_level(GraphOptimizationLevel::Disable)
            .unwrap()
            .with_no_environment_execution_providers()
            .unwrap()
            .with_execution_providers(providers(false))
            .unwrap()
            .commit_from_file(&p);
        match s {
            Ok(s) => {
                let outs: Vec<String> = s.outputs().iter().map(|o| format!("{}{:?}", o.name(), o.dtype().tensor_shape().map(|s| s.to_vec()))).collect();
                eprintln!(
                    "{}\n  in  {:?}\n  out {outs:?}",
                    p.display(),
                    inputs_of(&s).iter().map(|i| format!("{}:{:?}{:?}", i.name, i.ty, i.dims)).collect::<Vec<_>>()
                );
            }
            Err(e) => eprintln!("{}\n  FAILED {e}", p.display()),
        }
    }
}

fn make(ty: TensorElementType, shape: &[usize], seed: u64) -> DynValue {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next = move || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((x >> 33) as f64 / (1u64 << 31) as f64) as f32 * 2.0 - 1.0
    };
    let shape = shape.to_vec();
    match ty {
        TensorElementType::Float16 => Tensor::from_array((shape, (0..n).map(|_| half::f16::from_f32(next() * 0.5)).collect::<Vec<_>>())).unwrap().into_dyn(),
        // A scalar int64 is a sample rate (Silero's `sr`).
        TensorElementType::Int64 => Tensor::from_array((shape.clone(), vec![if shape.is_empty() { 16_000i64 } else { 0 }; n])).unwrap().into_dyn(),
        TensorElementType::Int32 => Tensor::from_array((shape, vec![0i32; n])).unwrap().into_dyn(),
        TensorElementType::Bool => Tensor::from_array((shape, vec![false; n])).unwrap().into_dyn(),
        _ => Tensor::from_array((shape, (0..n).map(|_| next() * 0.5).collect::<Vec<_>>())).unwrap().into_dyn(),
    }
}

// ---------------------------------------------------------------- the profile

/// A node of a profiled run with int64 tensors: its op, provider and largest int64 tensor.
#[derive(Debug, Clone)]
struct IntNode {
    op: String,
    provider: String,
    elems: u64,
    shape: Vec<i64>,
    /// Its int64 index tensor: the indices of Gather, GatherElements, GatherND and the Scatters,
    /// the output of Expand (0: none).
    index: u64,
    index_shape: Vec<i64>,
}

/// The ops whose second input is an index tensor.
const INDEXED: [&str; 6] = ["Gather", "GatherElements", "GatherND", "ScatterND", "ScatterElements", "Scatter"];

/// The nodes of ONNX Runtime's profile `json` with an int64 input or output, by node name (the
/// largest int64 tensor each one had over the profiled runs).
fn int64_nodes(json: &str) -> std::collections::BTreeMap<String, IntNode> {
    let v: serde_json::Value = serde_json::from_str(json).unwrap();
    let mut out = std::collections::BTreeMap::<String, IntNode>::new();
    for e in v.as_array().into_iter().flatten() {
        if e["cat"] != "Node" {
            continue;
        }
        let Some(name) = e["name"].as_str().and_then(|n| n.strip_suffix("_kernel_time")) else { continue };
        let args = &e["args"];
        let op_name = args["op_name"].as_str().unwrap_or("?");
        for key in ["input_type_shape", "output_type_shape"] {
            for (k, t) in args[key].as_array().into_iter().flatten().enumerate() {
                let is_index = (key == "input_type_shape" && k == 1 && INDEXED.contains(&op_name)) || (key == "output_type_shape" && op_name == "Expand");
                let Some(dims) = t.get("int64").and_then(|d| d.as_array()) else { continue };
                let shape: Vec<i64> = dims.iter().filter_map(serde_json::Value::as_i64).collect();
                let elems = shape.iter().map(|d| (*d).max(0) as u64).product::<u64>();
                let op = args["op_name"].as_str().unwrap_or("?").to_string();
                let provider = args["provider"].as_str().unwrap_or("?").replace("ExecutionProvider", "");
                let n = out.entry(name.to_string()).or_insert(IntNode { op, provider, elems: 0, shape: vec![], index: 0, index_shape: vec![] });
                if is_index && elems > n.index {
                    n.index = elems;
                    n.index_shape = shape.clone();
                }
                if elems > n.elems {
                    n.elems = elems;
                    n.shape = shape;
                }
            }
        }
    }
    out
}

/// One profiled run of `path` on CUDA (`cuda`) or the CPU with inputs of `shapes` (input order):
/// the int64 nodes and the session's own events (`model_loading_uri`, `session_initialization`, µs).
fn profiled(path: &Path, cuda: bool, shapes: &[Vec<usize>], tag: &str) -> Result<(std::collections::BTreeMap<String, IntNode>, Vec<(String, u64)>), String> {
    let dir = crate::testutil::temp(&format!("ort-index-{tag}"));
    let prefix = dir.join("profile");
    let mut s =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| session(path, cuda, Some(&prefix)))).map_err(|_| "the session failed to build".to_string())?;
    let ins = inputs_of(&s);
    if ins.len() != shapes.len() {
        return Err(format!("{} inputs, {} shapes", ins.len(), shapes.len()));
    }
    let values: Vec<(String, DynValue)> = ins.iter().zip(shapes).enumerate().map(|(k, (i, sh))| (i.name.clone(), make(i.ty, sh, k as u64 + 1))).collect();
    let r = s.run(values).map(|_| ()).map_err(|e| e.to_string());
    let file = s.end_profiling().map_err(|e| e.to_string())?;
    drop(s);
    let json = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&file);
    r?;
    let v: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    let sess = v
        .as_array()
        .into_iter()
        .flatten()
        .filter(|e| e["cat"] == "Session")
        .filter_map(|e| Some((e["name"].as_str()?.to_string(), e["dur"].as_u64()?)))
        .collect();
    Ok((int64_nodes(&json), sess))
}

// ---------------------------------------------------------------- the audit

/// A graph and the inputs the worker gives it at scale `s` (frames, rows, pixels of height, views).
struct Case {
    /// The file under the models or frame weights folder (`/` separators).
    file: &'static str,
    /// What `s` counts.
    unit: &'static str,
    /// The input shapes at scale `s`, in input order.
    shapes: fn(usize) -> Vec<Vec<usize>>,
    /// Two scales the growth is measured at (equal: the inputs don't scale).
    at: (usize, usize),
    /// The largest scale the worker gives it.
    app: usize,
}

fn up(v: usize, m: usize) -> usize {
    v.div_ceil(m) * m
}

/// A 16:9 frame `h` pixels high, both sides multiples of `m`: (width, height).
fn wide(h: usize, m: usize) -> (usize, usize) {
    (up(h * 16 / 9, m), up(h, m))
}

fn nhwc2(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 128);
    vec![vec![1, h, w, 3], vec![1, h, w, 3], vec![1, 1, 1, 1]]
}

fn nhwc_flow(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 128);
    vec![vec![1, h, w, 3], vec![1, h, w, 3]]
}

fn nhwc_synth(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 128);
    vec![vec![1, h, w, 3], vec![1, h, w, 3], vec![1, 6, h / 2, w / 2], vec![1, 1, 1, 1]]
}

fn depth_v2(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 14);
    vec![vec![1, 3, h, w]]
}

/// An any-view graph, one view `h` pixels high.
fn depth_views_h(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 14);
    vec![vec![1, 1, 3, h, w]]
}

/// An any-view graph, `n` views at 504 × 280.
fn depth_views_n(n: usize) -> Vec<Vec<usize>> {
    vec![vec![1, n, 3, 280, 504]]
}

fn sam2_decoder(_: usize) -> Vec<Vec<usize>> {
    vec![vec![1, 256, 64, 64], vec![1, 32, 256, 256], vec![1, 64, 128, 128], vec![1, 2, 2], vec![1, 2], vec![1, 1, 256, 256], vec![1], vec![1]]
}

fn upscaler(h: usize) -> Vec<Vec<usize>> {
    let (w, h) = wide(h, 2);
    vec![vec![1, 3, h, w]]
}

/// The audited graphs: every ONNX graph of the worker installed here (`at` equal: fixed inputs).
const CASES: &[Case] = &[
    // ClearVoice: 4 s windows (`clearvoice::WINDOW`): 496 feature frames, 751 mel frames.
    Case { file: "audio/clearvoice/mossformer2_se_48k.onnx", unit: "frames", shapes: |t| vec![vec![1, t, 180]], at: (496, 992), app: 496 },
    Case { file: "audio/clearvoice/mossformer2_sr_48k.onnx", unit: "frames", shapes: |t| vec![vec![1, 80, t]], at: (751, 1502), app: 751 },
    // DeepFilterNet3: the whole input in one pass, 100 frames/s; Voice Isolation's cache chunks are
    // 30 s with 5 s of context each side (4000 frames).
    Case { file: "audio/dfn3/enc.onnx", unit: "frames", shapes: |t| vec![vec![1, 1, t, 32], vec![1, 2, t, 96]], at: (2000, 4000), app: 4000 },
    Case {
        file: "audio/dfn3/erb_dec.onnx",
        unit: "frames",
        shapes: |t| vec![vec![1, t, 512], vec![1, 64, t, 8], vec![1, 64, t, 8], vec![1, 64, t, 16], vec![1, 64, t, 32]],
        at: (2000, 4000),
        app: 4000,
    },
    Case { file: "audio/dfn3/df_dec.onnx", unit: "frames", shapes: |t| vec![vec![1, t, 512], vec![1, 64, t, 96]], at: (2000, 4000), app: 4000 },
    Case { file: "audio/htdemucs/htdemucs_vocals.onnx", unit: "-", shapes: |_| vec![vec![1, 2, 343_980], vec![1, 4, 2048, 336]], at: (1, 1), app: 1 },
    // Sidon: 96 s chunks plus a tail under 1 s: at most 4851 encoder rows.
    Case { file: "audio/sidon/sidon_fe.onnx", unit: "rows", shapes: |r| vec![vec![1, r, 160]], at: (1213, 2426), app: 4851 },
    Case { file: "audio/sidon/sidon_dec.onnx", unit: "rows", shapes: |r| vec![vec![1, 1024, r]], at: (1213, 2426), app: 4851 },
    Case { file: "vad/silero_vad.onnx", unit: "-", shapes: |_| vec![vec![1, 512], vec![2, 1, 128], vec![]], at: (1, 1), app: 1 },
    // Depth Anything V2 at 518 px (High Detail goes up while it fits: 2160 here).
    Case { file: "frame-weights/depth/v2-small/model.onnx", unit: "px high", shapes: depth_v2, at: (518, 1036), app: 2160 },
    Case { file: "frame-weights/depth/v2-small/model_fp16.onnx", unit: "px high", shapes: depth_v2, at: (518, 1036), app: 2160 },
    Case { file: "frame-weights/depth/v2-large/model.onnx", unit: "px high", shapes: depth_v2, at: (518, 1036), app: 2160 },
    Case { file: "frame-weights/depth/v2-large/model_fp16.onnx", unit: "px high", shapes: depth_v2, at: (518, 1036), app: 2160 },
    Case { file: "frame-weights/depth/v2-large-fused/model.onnx", unit: "px high", shapes: depth_v2, at: (518, 1036), app: 2160 },
    // Any-view depth: up to 8 views (`depth::VIEW_WINDOW`), 504 px long side and up.
    Case { file: "frame-weights/depth/v3-large/model.onnx", unit: "px high", shapes: depth_views_h, at: (280, 560), app: 1078 },
    Case { file: "frame-weights/depth/v3-large/model.onnx", unit: "views", shapes: depth_views_n, at: (2, 4), app: 8 },
    Case { file: "frame-weights/depth/v3-large-fused/model.onnx", unit: "px high", shapes: depth_views_h, at: (280, 560), app: 1078 },
    Case { file: "frame-weights/depth/v3-large-fused/model.onnx", unit: "views", shapes: depth_views_n, at: (2, 4), app: 8 },
    Case { file: "frame-weights/depth/v3-mono-large/model.onnx", unit: "px high", shapes: depth_views_h, at: (280, 560), app: 1078 },
    Case {
        file: "frame-weights/depth/video-small/video_depth_anything_vits_fp32_op20_slim.onnx",
        unit: "-",
        shapes: |_| vec![vec![1, 32, 3, 518, 518]],
        at: (1, 1),
        app: 1,
    },
    Case {
        file: "frame-weights/depth/video-large/video_depth_anything_vitl_fp32.onnx",
        unit: "-",
        shapes: |_| vec![vec![1, 32, 3, 518, 518]],
        at: (1, 1),
        app: 1,
    },
    // Detection, segmentation, the scene classifier: fixed sizes.
    Case { file: "frame-weights/detect/yolov9c.onnx", unit: "-", shapes: |_| vec![vec![1, 3, 640, 640]], at: (1, 1), app: 1 },
    Case { file: "frame-weights/detect/yolov9s.onnx", unit: "-", shapes: |_| vec![vec![1, 3, 640, 640]], at: (1, 1), app: 1 },
    Case { file: "frame-weights/segment/isnetis.onnx", unit: "-", shapes: |_| vec![vec![1, 3, 1024, 1024]], at: (1, 1), app: 1 },
    Case {
        file: "frame-weights/maxxvit/sc_maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx",
        unit: "-",
        shapes: |_| vec![vec![6, 224, 224]],
        at: (1, 1),
        app: 1,
    },
    // Frame interpolation and flow at the frame's size (4K: 2160 px high; padded to 128 here).
    Case { file: "frame-weights/gmfss-union/gmfss-union-flow-fp32.onnx", unit: "px high", shapes: nhwc_flow, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/gmfss-union/gmfss-union-synth-fp16.onnx", unit: "px high", shapes: nhwc_synth, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/gmfss-union/gmfss-union-synth-fp32.onnx", unit: "px high", shapes: nhwc_synth, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/rife4.22/rife4.22-fp16.onnx", unit: "px high", shapes: nhwc2, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/rife4.22/rife4.22-fp32.onnx", unit: "px high", shapes: nhwc2, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/rife4.25/rife4.25-fp16.onnx", unit: "px high", shapes: nhwc2, at: (256, 512), app: 2160 },
    Case { file: "frame-weights/rife4.25/rife4.25-fp32.onnx", unit: "px high", shapes: nhwc2, at: (256, 512), app: 2160 },
    // The upscaler, SAM 2.1 (fixed 1024 px; up to 7 memories and 16 object pointers): the frame
    // weights folder.
    Case {
        file: "compact-onnx/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx",
        unit: "px high",
        shapes: upscaler,
        at: (256, 512),
        app: 2160,
    },
    Case { file: "sam2/tiny-encoder-fp16.onnx", unit: "-", shapes: |_| vec![vec![1, 3, 1024, 1024]], at: (1, 1), app: 1 },
    Case { file: "sam2/base_plus-encoder-fp16.onnx", unit: "-", shapes: |_| vec![vec![1, 3, 1024, 1024]], at: (1, 1), app: 1 },
    Case { file: "sam2/tiny-decoder.onnx", unit: "-", shapes: sam2_decoder, at: (1, 1), app: 1 },
    Case { file: "sam2/base_plus-decoder.onnx", unit: "-", shapes: sam2_decoder, at: (1, 1), app: 1 },
    Case {
        file: "sam2/base_plus-memory_attention-fp16.onnx",
        unit: "-",
        shapes: |_| vec![vec![1, 256, 64, 64], vec![7, 64, 64, 64], vec![7], vec![16, 256], vec![16]],
        at: (1, 1),
        app: 1,
    },
    Case {
        file: "sam2/base_plus-memory_encoder.onnx",
        unit: "-",
        shapes: |_| vec![vec![1, 256, 64, 64], vec![1, 1, 256, 256], vec![1, 1], vec![1]],
        at: (1, 1),
        app: 1,
    },
];

/// `file` under the models folder or the frame weights folder.
fn find(file: &str) -> Option<PathBuf> {
    [crate::testutil::models_dir(), crate::vision::tests::runtime_path("frameWeightsDir")].into_iter().flatten().map(|d| d.join(file)).find(|p| p.is_file())
}

/// One audit row: the node with the largest int64 tensor estimated at the worker's largest
/// scale, that tensor at the second scale, and the scale where it passes [`LIMIT`].
#[derive(Debug)]
struct Row {
    node: String,
    op: String,
    provider: String,
    shape: Vec<i64>,
    n2: u64,
    at_app: f64,
    crossing: Option<f64>,
}

type Nodes = std::collections::BTreeMap<String, IntNode>;

/// The node of `b` (the second scale) with the largest tensor `pick` estimated at the worker's
/// largest scale, from its growth since `a` (the first scale).
fn worst(case: &Case, a: &Nodes, b: &Nodes, pick: fn(&IntNode) -> (u64, &[i64])) -> Option<Row> {
    let ratio = case.at.1 as f64 / case.at.0 as f64;
    let mut best: Option<Row> = None;
    for (name, nb) in b {
        let (n2, shape) = pick(nb);
        if n2 == 0 {
            continue;
        }
        let n1 = a.get(name).map_or(n2, |n| pick(n).0).max(1);
        let k = if ratio > 1.0 { (n2 as f64 / n1 as f64).ln() / ratio.ln() } else { 0.0 };
        let at_app = n2 as f64 * (case.app as f64 / case.at.1 as f64).powf(k);
        let crossing = (k > 0.01).then(|| case.at.1 as f64 * (LIMIT as f64 / n2 as f64).powf(1.0 / k));
        if best.as_ref().is_none_or(|r| at_app > r.at_app) {
            best = Some(Row { node: name.clone(), op: nb.op.clone(), provider: nb.provider.clone(), shape: shape.to_vec(), n2, at_app, crossing });
        }
    }
    best
}

/// The worst index tensor and the worst int64 tensor of any kind of `case`.
fn audit(case: &Case, cuda: bool) -> Result<(Option<Row>, Option<Row>), String> {
    let path = find(case.file).ok_or("not installed")?;
    let (a, _) = profiled(&path, cuda, &(case.shapes)(case.at.0), "a")?;
    let b = if case.at.1 == case.at.0 { a.clone() } else { profiled(&path, cuda, &(case.shapes)(case.at.1), "b")?.0 };
    Ok((worst(case, &a, &b, |n| (n.index, &n.index_shape)), worst(case, &a, &b, |n| (n.elems, &n.shape))))
}

fn cell(r: Option<&Row>, unit: &str) -> String {
    let Some(r) = r else { return "none | | |".to_string() };
    format!(
        "{} {:?} `{}` {} ({}) | {:.2e}{} | {} |",
        r.n2,
        r.shape,
        r.node,
        r.op,
        r.provider,
        r.at_app,
        if r.at_app > LIMIT as f64 { " OVER" } else { "" },
        r.crossing.map_or("never".to_string(), |x| format!("{x:.0} {unit}"))
    )
}

/// Every installed graph's largest int64 index tensor (Gather /
/// GatherElements / GatherND / Scatter indices, Expand outputs) and largest int64 tensor of any
/// kind at the worker's sizes (profiled on CUDA when the build has it; the shapes are the CPU's
/// too). An index row past [`LIMIT`] at the worker's largest scale is a graph to compare on CUDA
/// against the CPU. `EC_AUDIT_ONLY=<part of a file name>` audits only the matching graphs.
#[test]
#[ignore = "needs the AI runtime, the models folder and (for CUDA) a CUDA build and GPU"]
fn audit_index_tensors() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    let cuda = e.device.ort.cuda;
    let only = std::env::var("EC_AUDIT_ONLY").ok();
    eprintln!("profiled on {}", if cuda { "CUDA" } else { "the CPU" });
    eprintln!("| graph | scales | kind | largest (2nd scale) | at the worker's largest | passes 2^24 at |");
    for c in CASES.iter().filter(|c| only.as_deref().is_none_or(|o| c.file.contains(o))) {
        let scale = if c.at.0 == c.at.1 { "fixed".to_string() } else { format!("{} / {} -> {} {}", c.at.0, c.at.1, c.app, c.unit) };
        match audit(c, cuda) {
            Ok((index, any)) => {
                eprintln!("| {} | {scale} | index | {}", c.file, cell(index.as_ref(), c.unit));
                eprintln!("| {} | {scale} | any int64 | {}", c.file, cell(any.as_ref(), c.unit));
            }
            Err(why) => eprintln!("| {} | {scale} | {why} | | | |", c.file),
        }
    }
}

// ---------------------------------------------------------------- item 2: ClearVoice's session build

/// A timed session of `path` on CUDA (`cuda`) at `level`, optimised model written to `save`.
fn timed(path: &Path, cuda: bool, level: GraphOptimizationLevel, save: Option<&Path>) -> (Session, f64) {
    let t = std::time::Instant::now();
    let mut b = Session::builder().unwrap().with_optimization_level(level).unwrap().with_no_environment_execution_providers().unwrap();
    b = b.with_execution_providers(providers(cuda)).unwrap();
    if let Some(p) = save {
        b = b.with_optimized_model_path(p).unwrap();
    }
    let s = b.commit_from_file(path).unwrap();
    (s, t.elapsed().as_secs_f64())
}

/// The first output of `s` for one input of `shape`, and the run's seconds.
fn first_out(s: &mut Session, shape: &[usize]) -> (Vec<f32>, f64) {
    let name = s.inputs()[0].name().to_string();
    let t = std::time::Instant::now();
    let out = s.run(vec![(name, make(TensorElementType::Float32, shape, 7))]).unwrap();
    let v = out[0].try_extract_tensor::<f32>().unwrap().1.to_vec();
    (v, t.elapsed().as_secs_f64())
}

/// Where ClearVoice's 12-14 s session build goes. Per network: the
/// build at each optimisation level, the profiler's own split (model loading, initialisation),
/// the nodes left after optimisation, and a build from an optimised copy written by the first.
#[test]
#[ignore = "needs the AI runtime, ClearVoice's exports and (for CUDA) a CUDA build and GPU"]
fn clearvoice_session_build() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    let cuda = e.device.ort.cuda;
    for (file, shape) in [("audio/clearvoice/mossformer2_se_48k.onnx", vec![1, 496, 180]), ("audio/clearvoice/mossformer2_sr_48k.onnx", vec![1, 80, 751])] {
        let Some(path) = find(file) else {
            eprintln!("{file}: not installed");
            continue;
        };
        eprintln!("{file} on {}", if cuda { "CUDA" } else { "the CPU" });
        // The profiler's split and the nodes a run executes.
        let dir = crate::testutil::temp("cv-build");
        let (_, sess) = profiled(&path, cuda, std::slice::from_ref(&shape), "cv").unwrap();
        eprintln!("  profile: {sess:?}");
        let mut s = session(&path, cuda, Some(&dir.join("p")));
        first_out(&mut s, &shape);
        let f = s.end_profiling().unwrap();
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let _ = std::fs::remove_file(&f);
        let run_nodes =
            json.as_array().unwrap().iter().filter(|e| e["cat"] == "Node" && e["name"].as_str().is_some_and(|n| n.ends_with("_kernel_time"))).count();
        eprintln!("  nodes run after optimisation (All): {run_nodes}");
        drop(s);
        for (name, level) in [
            ("Disable", GraphOptimizationLevel::Disable),
            ("Basic", GraphOptimizationLevel::Level1),
            ("Extended", GraphOptimizationLevel::Level2),
            ("All", GraphOptimizationLevel::All),
        ]
        .into_iter()
        .filter(|(n, _)| std::env::var_os("EC_CV_QUICK").is_none() || *n == "All")
        {
            let (mut s, secs) = timed(&path, cuda, level, None);
            let (_, first) = first_out(&mut s, &shape);
            let (_, second) = first_out(&mut s, &shape);
            eprintln!("  {name}: build {secs:.2} s, first run {first:.2} s, next {second:.3} s");
        }
        // An optimised copy, written by an All build and read back without optimising.
        let copy = dir.join("opt.onnx");
        let (mut s, secs) = timed(&path, cuda, GraphOptimizationLevel::All, Some(&copy));
        let (want, _) = first_out(&mut s, &shape);
        drop(s);
        eprintln!("  All + writing the copy: {secs:.2} s ({} MB)", std::fs::metadata(&copy).map(|m| m.len() / 1_000_000).unwrap_or(0));
        for (name, level) in [("Disable", GraphOptimizationLevel::Disable), ("All", GraphOptimizationLevel::All)] {
            let (mut s, secs) = timed(&copy, cuda, level, None);
            let (got, first) = first_out(&mut s, &shape);
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("  copy at {name}: build {secs:.2} s, first run {first:.2} s, max diff {d:.2e}");
        }
        // The same copy in ONNX Runtime's own format (a flatbuffer: no protobuf to parse).
        let ort_copy = dir.join("opt.ort");
        let b = Session::builder().unwrap().with_optimization_level(GraphOptimizationLevel::All).unwrap().with_no_environment_execution_providers().unwrap();
        let b = b.with_execution_providers(providers(cuda)).unwrap().with_config_entry("session.save_model_format", "ORT").unwrap();
        match b.with_optimized_model_path(&ort_copy).unwrap().commit_from_file(&path) {
            Ok(s) => {
                drop(s);
                let t = std::time::Instant::now();
                let b = Session::builder()
                    .unwrap()
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .unwrap()
                    .with_no_environment_execution_providers()
                    .unwrap();
                match b.with_execution_providers(providers(cuda)).unwrap().commit_from_file(&ort_copy) {
                    Ok(mut s) => {
                        let secs = t.elapsed().as_secs_f64();
                        let (got, first) = first_out(&mut s, &shape);
                        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        eprintln!("  ORT-format copy at Disable: build {secs:.2} s, first run {first:.2} s, max diff {d:.2e}");
                    }
                    Err(e) => eprintln!("  ORT-format copy failed to open: {e}"),
                }
            }
            Err(e) => eprintln!("  ORT-format copy failed to write: {e}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------- the guards

/// Sidon's guard (`59b447e0`): the encoder's export builds its relative-position
/// indices in four row blocks, so its largest Gather index tensor is `⌈L / 4⌉ × L` for `L` rows
/// (the audit: `[1213, 4851]` at the longest chunk). The longest chunk the worker gives it (96 s
/// plus a tail under 1 s) stays under 2^24 that way, and past the `L × L` the flat export failed
/// at, so the blocks are still needed. Fails when a longer chunk outgrows the blocks.
#[test]
fn sidon_chunks_keep_the_encoder_s_index_blocks_under_2_24() {
    use crate::audio::sidon::{CHUNK, PAD, chunks, features};
    let longest = (CHUNK..CHUNK + 2 * 16_000).step_by(16).flat_map(chunks).map(|(a, b)| b - a).max().unwrap();
    let (rows, _) = features(&vec![0.0; longest + 2 * PAD]);
    eprintln!("longest chunk {longest} samples: {rows} rows");
    assert!(rows as u64 * rows as u64 > LIMIT, "{rows} rows: the flat export would be under 2^24 too");
    assert!((rows.div_ceil(4) * rows) as u64 <= LIMIT, "{rows} rows: the encoder's index blocks pass 2^24");
}

// ---------------------------------------------------------------- one-node graphs

/// Protobuf wire format: a varint.
fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A varint field.
fn int_field(out: &mut Vec<u8>, field: u64, v: u64) {
    varint(out, field << 3);
    varint(out, v);
}

/// A length-delimited field (bytes, a string or a message).
fn bytes_field(out: &mut Vec<u8>, field: u64, b: &[u8]) {
    varint(out, (field << 3) | 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

/// An ONNX `ValueInfoProto`: a tensor `name` of element type `elem` (1 float, 7 int64), `dims`.
fn value_info(name: &str, elem: u64, dims: &[usize]) -> Vec<u8> {
    let mut shape = vec![];
    for d in dims {
        let mut dim = vec![];
        int_field(&mut dim, 1, *d as u64);
        bytes_field(&mut shape, 1, &dim);
    }
    let mut tensor = vec![];
    int_field(&mut tensor, 1, elem);
    bytes_field(&mut tensor, 2, &shape);
    let mut ty = vec![];
    bytes_field(&mut ty, 1, &tensor);
    let mut v = vec![];
    bytes_field(&mut v, 1, name.as_bytes());
    bytes_field(&mut v, 2, &ty);
    v
}

/// A model of one `op` node (opset 17) from `inputs` to `output` (name, element type, dims).
fn one_node(op: &str, inputs: &[(&str, u64, Vec<usize>)], output: (&str, u64, Vec<usize>)) -> Vec<u8> {
    let mut node = vec![];
    for (n, ..) in inputs {
        bytes_field(&mut node, 1, n.as_bytes());
    }
    bytes_field(&mut node, 2, output.0.as_bytes());
    bytes_field(&mut node, 3, b"n");
    bytes_field(&mut node, 4, op.as_bytes());
    let mut graph = vec![];
    bytes_field(&mut graph, 1, &node);
    bytes_field(&mut graph, 2, b"g");
    for (n, e, d) in inputs {
        bytes_field(&mut graph, 11, &value_info(n, *e, d));
    }
    bytes_field(&mut graph, 12, &value_info(output.0, output.1, &output.2));
    let mut opset = vec![];
    bytes_field(&mut opset, 1, b"");
    int_field(&mut opset, 2, 17);
    let mut model = vec![];
    int_field(&mut model, 1, 8);
    bytes_field(&mut model, 8, &opset);
    bytes_field(&mut model, 7, &graph);
    model
}

/// The output of the one-node `model` on CUDA (`cuda`) or the CPU.
fn run_model(model: &[u8], cuda: bool, inputs: Vec<(&str, DynValue)>) -> Vec<f32> {
    let mut s = Session::builder()
        .unwrap()
        .with_optimization_level(GraphOptimizationLevel::All)
        .unwrap()
        .with_no_environment_execution_providers()
        .unwrap()
        .with_execution_providers(providers(cuda))
        .unwrap()
        .commit_from_memory(model)
        .unwrap();
    let out = s.run(inputs).unwrap();
    out[0].try_extract_tensor::<f32>().unwrap().1.to_vec()
}

/// The positions where `got` differs from `want`: how many, the first and the last.
fn wrong(got: &[f32], want: &[f32]) -> (usize, Option<usize>, Option<usize>) {
    let bad: Vec<usize> = got.iter().zip(want).enumerate().filter(|(_, (g, w))| g != w).map(|(i, _)| i).collect();
    (bad.len() + got.len().abs_diff(want.len()), bad.first().copied(), bad.last().copied())
}

fn f32s(shape: Vec<usize>, v: Vec<f32>) -> DynValue {
    Tensor::from_array((shape, v)).unwrap().into_dyn()
}

fn i64s(shape: Vec<usize>, v: Vec<i64>) -> DynValue {
    Tensor::from_array((shape, v)).unwrap().into_dyn()
}

/// Gather of a 1-D table by an `L × L` int64 index (the relative-position term the earlier review
/// found wrong on CUDA): CUDA's output against the exact answer, `L` under and past 2^24 elements.
fn gather_case(l: usize, cuda: bool) -> (usize, Option<usize>, Option<usize>) {
    let k = 2 * l - 1;
    let table: Vec<f32> = (0..k).map(|i| i as f32).collect();
    let idx: Vec<i64> = (0..l * l).map(|p| ((p / l) as i64 - (p % l) as i64) + l as i64 - 1).collect();
    let want: Vec<f32> = idx.iter().map(|i| table[*i as usize]).collect();
    let model = one_node("Gather", &[("t", 1, vec![k]), ("i", 7, vec![l, l])], ("y", 1, vec![l, l]));
    let got = run_model(&model, cuda, vec![("t", f32s(vec![k], table)), ("i", i64s(vec![l, l], idx))]);
    wrong(&got, &want)
}

/// GatherElements of an `L × L` table by an `L × L` int64 index along axis 0.
fn gather_elements_case(l: usize, cuda: bool) -> (usize, Option<usize>, Option<usize>) {
    let table: Vec<f32> = (0..l * l).map(|i| (i % 65_521) as f32).collect();
    let idx: Vec<i64> = (0..l * l).map(|p| ((p / l + p % l) % l) as i64).collect();
    let want: Vec<f32> = idx.iter().enumerate().map(|(p, r)| table[*r as usize * l + p % l]).collect();
    let model = one_node("GatherElements", &[("t", 1, vec![l, l]), ("i", 7, vec![l, l])], ("y", 1, vec![l, l]));
    let got = run_model(&model, cuda, vec![("t", f32s(vec![l, l], table)), ("i", i64s(vec![l, l], idx))]);
    wrong(&got, &want)
}

/// ScatterND of `n` values into `n` places (a permutation, `[n, 1]` int64 indices: GMFSS's
/// splat's index shape).
fn scatter_nd_case(n: usize, cuda: bool) -> (usize, Option<usize>, Option<usize>) {
    let idx: Vec<i64> = (0..n).map(|i| ((i * 7 + 3) % n) as i64).collect();
    let updates: Vec<f32> = (0..n).map(|i| (i % 65_521) as f32 + 1.0).collect();
    let mut want = vec![0.0f32; n];
    for (i, u) in idx.iter().zip(&updates) {
        want[*i as usize] = *u;
    }
    let model = one_node("ScatterND", &[("d", 1, vec![n]), ("i", 7, vec![n, 1]), ("u", 1, vec![n])], ("y", 1, vec![n]));
    let got = run_model(&model, cuda, vec![("d", f32s(vec![n], vec![0.0; n])), ("i", i64s(vec![n, 1], idx)), ("u", f32s(vec![n], updates))]);
    wrong(&got, &want)
}

/// The canary: does ONNX Runtime's CUDA provider still get index ops wrong past 2^24 int64 index
/// elements? Gather and GatherElements over `L × L` indices (4095: under; 4097 and 4105, `L % 8
/// == 1`: past) and ScatterND over `[n, 1]` indices (GMFSS's splat; under and past). Prints
/// what it finds; asserts only the sizes under 2^24 (a fix in a later ONNX Runtime turns the
/// past rows clean, which is when the guards above may go).
#[test]
#[ignore = "needs the AI runtime, a CUDA build and GPU"]
fn cuda_index_ops_past_2_24() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    if !e.device.ort.cuda {
        eprintln!("skipped: needs a CUDA build and GPU");
        return;
    }
    let mut under_ok = true;
    for l in [4095usize, 4097, 4105] {
        let elems = (l * l) as u64;
        for (op, r) in [("Gather", gather_case(l, true)), ("GatherElements", gather_elements_case(l, true))] {
            eprintln!(
                "{op} L = {l} ({elems} index elements, {} 2^24): {} wrong (first {:?}, last {:?} of {elems})",
                if elems > LIMIT { "past" } else { "under" },
                r.0,
                r.1,
                r.2
            );
            under_ok &= elems > LIMIT || r.0 == 0;
        }
    }
    for n in [LIMIT as usize - 8, LIMIT as usize + 9, 17_825_792] {
        let r = scatter_nd_case(n, true);
        eprintln!("ScatterND n = {n} ({} 2^24): {} wrong (first {:?}, last {:?})", if n as u64 > LIMIT { "past" } else { "under" }, r.0, r.1, r.2);
        under_ok &= n as u64 > LIMIT || r.0 == 0;
    }
    // The CPU, the reference: right at every size.
    assert_eq!(gather_case(4097, false).0, 0);
    assert!(under_ok, "an index op went wrong under 2^24");
}

/// Gather of a 1-D table by a 1-D int64 index of `n` elements, and of a `[k, 2]` table (an even
/// output of `2n`).
fn gather_flat_case(n: usize, width: usize, cuda: bool) -> (usize, Option<usize>, Option<usize>) {
    let k = 1000;
    let table: Vec<f32> = (0..k * width).map(|i| i as f32).collect();
    let idx: Vec<i64> = (0..n).map(|p| ((p * 31) % k) as i64).collect();
    let want: Vec<f32> = idx.iter().flat_map(|i| (0..width).map(move |c| (*i as usize * width + c) as f32)).collect();
    let (tshape, oshape) = if width == 1 { (vec![k], vec![n]) } else { (vec![k, width], vec![n, width]) };
    let model = one_node("Gather", &[("t", 1, tshape.clone()), ("i", 7, vec![n])], ("y", 1, oshape));
    let got = run_model(&model, cuda, vec![("t", f32s(tshape, table)), ("i", i64s(vec![n], idx))]);
    wrong(&got, &want)
}

/// Which sizes the CUDA Gather gets wrong: 1-D indices just past 2^24 (odd and even counts),
/// and the same indices into a two-wide table (the output twice as long, even).
#[test]
#[ignore = "needs the AI runtime, a CUDA build and GPU"]
fn cuda_gather_sizes_past_2_24() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    if !e.device.ort.cuda {
        eprintln!("skipped: needs a CUDA build and GPU");
        return;
    }
    let base = LIMIT as usize;
    for n in [base + 1, base + 2, base + 3, base + 5, base + 17, base + 1025, 4097 * 4097, 4105 * 4105, 4801 * 4801, base * 2 + 1, base * 2 + 3] {
        for width in [1, 2] {
            for run in 0..2 {
                let r = gather_flat_case(n, width, true);
                eprintln!(
                    "Gather n = {n} (2^24 + {}), width {width}, run {run}: {} wrong (first {:?}, last {:?}; output {})",
                    n - base,
                    r.0,
                    r.1,
                    r.2,
                    n * width
                );
            }
        }
    }
}
