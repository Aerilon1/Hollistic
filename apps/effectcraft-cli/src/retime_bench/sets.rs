//! The bench's test sets: the built-in synthetic set, the bench's own manifest
//! (`bench.json`), and loaders for the ATD-12K and AnimeRun layouts (both unverified here until
//! the user has the data: each fails with a message naming what it expected).
//!
//! Manifest (`bench.json`, paths relative to its folder or absolute):
//! `{"version": 1, "name": "…", "triplets": [{"name", "a", "gt", "b", "t", "split"?}],
//! "flowPairs": [{"name", "a", "b", "flo", "split"?}], "clips": [{"name", "frames": […], "drawnOn"}]}`.

use std::path::{Path, PathBuf};

use effectcraft_raster::Image;
use serde_json::{Value, json};

use super::synth;

/// Manifest format version.
pub const MANIFEST_VERSION: u64 = 1;
/// The `.flo` magic number (Middlebury).
pub const FLO_MAGIC: f32 = 202021.25;
/// Largest `.flo` side accepted (a corrupt header must not allocate gigabytes).
const FLO_MAX_SIDE: i32 = 1 << 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Test => "test",
        }
    }
    /// The stable 80 / 20 split by a hash of the item name.
    pub fn of(name: &str) -> Split {
        if synth::fnv(name).is_multiple_of(5) { Split::Test } else { Split::Train }
    }
    fn parse(s: &str) -> Option<Split> {
        match s {
            "train" => Some(Split::Train),
            "test" => Some(Split::Test),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Source {
    Synth(usize),
    Jump(usize),
    /// A `warps` scene.
    Warp(usize),
    Triplet {
        a: PathBuf,
        gt: PathBuf,
        b: PathBuf,
        t: f32,
    },
    FlowPair {
        a: PathBuf,
        b: PathBuf,
        flo: PathBuf,
    },
}

/// One bench item before loading.
#[derive(Clone, Debug, PartialEq)]
pub struct ItemRef {
    pub name: String,
    pub split: Split,
    source: Source,
}

/// A timing clip: frames of a shot drawn on `drawn_on`s.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipRef {
    pub name: String,
    pub frames: Vec<PathBuf>,
    pub drawn_on: u32,
}

/// Ground-truth flow from A to B (and B to A, occlusions, when the set has them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GtFlow {
    pub w: u32,
    pub h: u32,
    pub fw: Vec<[f32; 2]>,
    pub bw: Option<Vec<[f32; 2]>>,
    pub occ_fw: Option<Vec<bool>>,
}

/// A loaded item: the two source frames, the in-between ground truth at `t` (triplets) and the
/// A → B flow (flow pairs, synthetic).
#[derive(Clone, Debug, Default)]
pub struct Item {
    pub name: String,
    pub a: Image,
    pub b: Image,
    pub gt: Option<Image>,
    pub t: f32,
    pub flow: Option<GtFlow>,
}

/// A test set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Set {
    pub name: String,
    /// `synthetic`, `manifest`, `atd12k`, `animerun`.
    pub layout: &'static str,
    pub items: Vec<ItemRef>,
    pub clips: Vec<ClipRef>,
}

/// The built-in synthetic set (no files).
pub fn synthetic() -> Set {
    let items = (0..synth::SCENES).map(|i| ItemRef { name: synth::scene_name(i), split: Split::of(&synth::scene_name(i)), source: Source::Synth(i) }).collect();
    Set { name: "synthetic".into(), layout: "synthetic", items, clips: vec![] }
}

/// The built-in large-jump set (no files): small cels jumping 60-120 px.
pub fn jumps() -> Set {
    let items =
        (0..synth::JUMP_SCENES).map(|i| ItemRef { name: synth::jump_name(i), split: Split::of(&synth::jump_name(i)), source: Source::Jump(i) }).collect();
    Set { name: "jumps".into(), layout: "synthetic", items, clips: vec![] }
}

/// The built-in hard-warp set (no files): still fixtures bent by cels passing close by.
pub fn warps() -> Set {
    let items =
        (0..synth::WARP_SCENES).map(|i| ItemRef { name: synth::warp_name(i), split: Split::of(&synth::warp_name(i)), source: Source::Warp(i) }).collect();
    Set { name: "warps".into(), layout: "synthetic", items, clips: vec![] }
}

/// Open `set`: `synthetic`, `jumps`, `warps`, a folder path, or a folder name under the data folder.
pub fn open(set: &str, data: impl FnOnce() -> Result<PathBuf, String>) -> Result<Set, String> {
    if set == "synthetic" {
        return Ok(synthetic());
    }
    if set == "jumps" {
        return Ok(jumps());
    }
    if set == "warps" {
        return Ok(warps());
    }
    let p = Path::new(set);
    let dir = if p.is_dir() { p.to_path_buf() } else { data()?.join(set) };
    open_dir(&dir)
}

/// Open a set folder by its layout.
pub fn open_dir(dir: &Path) -> Result<Set, String> {
    if !dir.is_dir() {
        return Err(format!("set folder not found: {}", dir.display()));
    }
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "set".into());
    let manifest = dir.join("bench.json");
    if manifest.is_file() {
        let text = std::fs::read_to_string(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest.display()))?;
        return from_manifest(&v, dir);
    }
    if anime_run_roots(dir).next().is_some() {
        return anime_run(dir, name);
    }
    let atd = atd12k(dir, name)?;
    if !atd.items.is_empty() {
        return Ok(atd);
    }
    Err(format!(
        "no bench set in {}: expected a bench.json manifest (retime-bench prepare-clip writes one), an ATD-12K layout \
         (<triplet>/frame1.png, frame2.png, frame3.png, optionally under train_*/test_* folders) or an AnimeRun layout \
         ([train|test]/Frame_Anime/<scene>/original/*.png with [train|test]/Flow/<scene>/forward/*.flo)",
        dir.display()
    ))
}

fn resolve(base: &Path, p: &str) -> PathBuf {
    let q = Path::new(p);
    if q.is_absolute() { q.to_path_buf() } else { base.join(q) }
}

fn split_field(v: &Value, name: &str) -> Split {
    v.get("split").and_then(Value::as_str).and_then(Split::parse).unwrap_or_else(|| Split::of(name))
}

/// A set from a parsed manifest whose relative paths are relative to `base`.
pub fn from_manifest(v: &Value, base: &Path) -> Result<Set, String> {
    let s = |o: &Value, k: &str| o.get(k).and_then(Value::as_str).map(str::to_string);
    let mut items = vec![];
    for (i, tr) in v.get("triplets").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let name = s(tr, "name").unwrap_or_else(|| format!("triplet-{i:05}"));
        let (Some(a), Some(gt), Some(b)) = (s(tr, "a"), s(tr, "gt"), s(tr, "b")) else {
            return Err(format!("bench.json: triplet {name} needs a, gt and b"));
        };
        let t = tr.get("t").and_then(Value::as_f64).unwrap_or(0.5) as f32;
        if !(0.0..=1.0).contains(&t) {
            return Err(format!("bench.json: triplet {name}: t {t} is outside 0..1"));
        }
        items.push(ItemRef {
            split: split_field(tr, &name),
            source: Source::Triplet { a: resolve(base, &a), gt: resolve(base, &gt), b: resolve(base, &b), t },
            name,
        });
    }
    for (i, fp) in v.get("flowPairs").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let name = s(fp, "name").unwrap_or_else(|| format!("pair-{i:05}"));
        let (Some(a), Some(b), Some(flo)) = (s(fp, "a"), s(fp, "b"), s(fp, "flo")) else {
            return Err(format!("bench.json: flow pair {name} needs a, b and flo"));
        };
        items.push(ItemRef {
            split: split_field(fp, &name),
            source: Source::FlowPair { a: resolve(base, &a), b: resolve(base, &b), flo: resolve(base, &flo) },
            name,
        });
    }
    let mut clips = vec![];
    for (i, c) in v.get("clips").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let frames = c.get("frames").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(|f| resolve(base, f)).collect();
        let drawn_on = c.get("drawnOn").and_then(Value::as_u64).unwrap_or(1).clamp(1, 12) as u32;
        clips.push(ClipRef { name: s(c, "name").unwrap_or_else(|| format!("clip-{i:03}")), frames, drawn_on });
    }
    let name = s(v, "name").or_else(|| base.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "set".into());
    Ok(Set { name, layout: "manifest", items, clips })
}

/// The manifest of `set` (paths relative to `base` when they are under it).
pub fn to_manifest(set: &Set, base: &Path) -> Value {
    let rel = |p: &Path| p.strip_prefix(base).unwrap_or(p).to_string_lossy().replace('\\', "/");
    let mut triplets = vec![];
    let mut pairs = vec![];
    for it in &set.items {
        match &it.source {
            Source::Triplet { a, gt, b, t } => {
                triplets.push(json!({"name": it.name, "a": rel(a), "gt": rel(gt), "b": rel(b), "t": t, "split": it.split.name()}))
            }
            Source::FlowPair { a, b, flo } => pairs.push(json!({"name": it.name, "a": rel(a), "b": rel(b), "flo": rel(flo), "split": it.split.name()})),
            Source::Synth(_) | Source::Jump(_) | Source::Warp(_) => {}
        }
    }
    let clips: Vec<Value> =
        set.clips.iter().map(|c| json!({"name": c.name, "frames": c.frames.iter().map(|f| rel(f)).collect::<Vec<_>>(), "drawnOn": c.drawn_on})).collect();
    json!({"version": MANIFEST_VERSION, "name": set.name, "triplets": triplets, "flowPairs": pairs, "clips": clips})
}

fn sorted_entries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    v.sort();
    v
}

fn with_ext(dir: &Path, stem: &str) -> Option<PathBuf> {
    ["png", "jpg", "jpeg"].iter().map(|e| dir.join(format!("{stem}.{e}"))).find(|p| p.is_file())
}

fn split_from_path(p: &Path, name: &str) -> Split {
    let s = p.to_string_lossy().to_ascii_lowercase();
    if s.contains("test") {
        Split::Test
    } else if s.contains("train") {
        Split::Train
    } else {
        Split::of(name)
    }
}

/// ATD-12K (unverified here): one folder per triplet with `frame1`, `frame2` (the ground truth)
/// and `frame3` (`.png` / `.jpg`), directly under `dir` or one level down (`train_10k_540p\…`).
pub fn atd12k(dir: &Path, name: String) -> Result<Set, String> {
    let mut items = vec![];
    let mut visit = |d: &Path| {
        if let (Some(a), Some(gt), Some(b)) = (with_ext(d, "frame1"), with_ext(d, "frame2"), with_ext(d, "frame3")) {
            let n = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            items.push(ItemRef { split: split_from_path(d.strip_prefix(dir).unwrap_or(d), &n), name: n, source: Source::Triplet { a, gt, b, t: 0.5 } });
            true
        } else {
            false
        }
    };
    for d in sorted_entries(dir).into_iter().filter(|p| p.is_dir()) {
        if !visit(&d) {
            for dd in sorted_entries(&d).into_iter().filter(|p| p.is_dir()) {
                visit(&dd);
            }
        }
    }
    Ok(Set { name, layout: "atd12k", items, clips: vec![] })
}

/// The AnimeRun roots under `dir`: `dir` itself or its `train` / `test` folders, each holding
/// `Frame_Anime` and `Flow`.
fn anime_run_roots(dir: &Path) -> impl Iterator<Item = PathBuf> {
    [dir.to_path_buf(), dir.join("train"), dir.join("test")].into_iter().filter(|r| r.join("Frame_Anime").is_dir() && r.join("Flow").is_dir())
}

/// AnimeRun (unverified here): `Frame_Anime\<scene>\original\*.png` with the forward flow of
/// consecutive frames in `Flow\<scene>\forward\*.flo` (pair i = frames i, i + 1 and flow i).
pub fn anime_run(dir: &Path, name: String) -> Result<Set, String> {
    let mut items = vec![];
    for root in anime_run_roots(dir) {
        for scene in sorted_entries(&root.join("Frame_Anime")).into_iter().filter(|p| p.is_dir()) {
            let sname = scene.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let frames: Vec<PathBuf> =
                sorted_entries(&scene.join("original")).into_iter().filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))).collect();
            let flows: Vec<PathBuf> = sorted_entries(&root.join("Flow").join(&sname).join("forward"))
                .into_iter()
                .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("flo")))
                .collect();
            if frames.len() < 2 || flows.is_empty() {
                return Err(format!(
                    "AnimeRun layout: scene {} needs original\\*.png frames and Flow\\{sname}\\forward\\*.flo (found {} frames, {} flows)",
                    scene.display(),
                    frames.len(),
                    flows.len()
                ));
            }
            for (i, flo) in flows.iter().enumerate().take(frames.len() - 1) {
                let n = format!("{sname}-{i:04}");
                items.push(ItemRef {
                    split: split_from_path(root.strip_prefix(dir).unwrap_or(&root), &n),
                    name: n,
                    source: Source::FlowPair { a: frames[i].clone(), b: frames[i + 1].clone(), flo: flo.clone() },
                });
            }
        }
    }
    Ok(Set { name, layout: "animerun", items, clips: vec![] })
}

/// Load a PNG / JPEG as an image.
pub fn load_image(p: &Path) -> Result<Image, String> {
    let img = image::open(p).map_err(|e| format!("{}: {e}", p.display()))?.to_rgba8();
    Ok(Image::from_rgba8(img.width(), img.height(), img.as_raw()))
}

impl Set {
    /// Load one item.
    pub fn load(&self, item: &ItemRef) -> Result<Item, String> {
        match &item.source {
            Source::Synth(_) | Source::Jump(_) | Source::Warp(_) => {
                let s = match &item.source {
                    Source::Jump(i) => synth::jump_triplet(*i),
                    Source::Warp(i) => synth::warp_triplet(*i),
                    Source::Synth(i) => synth::triplet(*i),
                    _ => return Err(format!("{}: not a built-in scene", item.name)),
                };
                let (w, h) = (s.a.width, s.a.height);
                Ok(Item {
                    name: item.name.clone(),
                    a: s.a,
                    b: s.b,
                    gt: Some(s.gt),
                    t: 0.5,
                    flow: Some(GtFlow { w, h, fw: s.flow.fw, bw: Some(s.flow.bw), occ_fw: Some(s.flow.occ_fw) }),
                })
            }
            Source::Triplet { a, gt, b, t } => {
                let (a, gt, b) = (load_image(a)?, load_image(gt)?, load_image(b)?);
                if (a.width, a.height) != (b.width, b.height) || (a.width, a.height) != (gt.width, gt.height) {
                    return Err(format!("{}: the three frames differ in size", item.name));
                }
                Ok(Item { name: item.name.clone(), a, b, gt: Some(gt), t: *t, flow: None })
            }
            Source::FlowPair { a, b, flo } => {
                let (a, b) = (load_image(a)?, load_image(b)?);
                let (w, h, fw) = read_flo(&std::fs::read(flo).map_err(|e| format!("{}: {e}", flo.display()))?)?;
                if (w, h) != (a.width, a.height) || (a.width, a.height) != (b.width, b.height) {
                    return Err(format!("{}: flow {w}x{h} vs frames {}x{}", item.name, a.width, a.height));
                }
                Ok(Item { name: item.name.clone(), a, b, gt: None, t: 0.5, flow: Some(GtFlow { w, h, fw, bw: None, occ_fw: None }) })
            }
        }
    }
}

/// Parse a Middlebury `.flo`: magic 202021.25, width, height (i32), then (u, v) f32 pairs, all
/// little-endian.
pub fn read_flo(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 2]>), String> {
    let word = |i: usize| bytes.get(i * 4..i * 4 + 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).ok_or_else(|| ".flo: truncated header".to_string());
    let magic = f32::from_le_bytes(word(0)?);
    if magic != FLO_MAGIC {
        return Err(format!(".flo: bad magic {magic} (expected {FLO_MAGIC})"));
    }
    let (w, h) = (i32::from_le_bytes(word(1)?), i32::from_le_bytes(word(2)?));
    if w <= 0 || h <= 0 || w > FLO_MAX_SIDE || h > FLO_MAX_SIDE {
        return Err(format!(".flo: bad size {w}x{h}"));
    }
    let n = w as usize * h as usize;
    let body = bytes.get(12..).unwrap_or(&[]);
    if body.len() != n * 8 {
        return Err(format!(".flo: {w}x{h} needs {} bytes of flow, found {}", n * 8, body.len()));
    }
    let v = body.as_chunks::<8>().0.iter().map(|c| [f32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]])]).collect();
    Ok((w as u32, h as u32, v))
}

/// Encode a `.flo`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn write_flo(w: u32, h: u32, v: &[[f32; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + v.len() * 8);
    out.extend_from_slice(&FLO_MAGIC.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    for p in v {
        out.extend_from_slice(&p[0].to_le_bytes());
        out.extend_from_slice(&p[1].to_le_bytes());
    }
    out
}

/// `prepare-clip`: a shot drawn on 1's (PNGs sorted by name) → triplets by dropping `drop`
/// frames between kept ones; each dropped frame is the ground truth at its fraction.
pub fn prepare_clip(frames: &[PathBuf], name: &str, drop: usize) -> Result<Set, String> {
    let drop = drop.max(1);
    let step = drop + 1;
    if frames.len() < step + 1 {
        return Err(format!("prepare-clip: {} frames, need at least {} for --drop {drop}", frames.len(), step + 1));
    }
    let mut items = vec![];
    let mut i = 0;
    while i + step < frames.len() {
        for j in 1..step {
            let n = format!("{name}-{:05}-{j}", i);
            items.push(ItemRef {
                split: Split::of(&format!("{name}-{i:05}")),
                name: n,
                source: Source::Triplet { a: frames[i].clone(), gt: frames[i + j].clone(), b: frames[i + step].clone(), t: j as f32 / step as f32 },
            });
        }
        i += step;
    }
    let clips = vec![ClipRef { name: name.to_string(), frames: frames.to_vec(), drawn_on: 1 }];
    Ok(Set { name: name.to_string(), layout: "manifest", items, clips })
}

/// The PNGs of a folder, sorted by name.
pub fn pngs(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !dir.is_dir() {
        return Err(format!("not a folder: {}", dir.display()));
    }
    Ok(sorted_entries(dir).into_iter().filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))).collect())
}

/// One line per public set: name, source, size, licence note (all unverified here). The bench
/// never downloads them; fetching one is the user's call.
pub const DATASETS: &[(&str, &str, &str, &str)] = &[
    ("ATD-12K", "the AnimeInterp project page (Siyao et al., CVPR 2021)", "about 12 000 triplets, several GB", "research use only (unverified here)"),
    ("AnimeRun", "the AnimeRun project page (Siyao et al., NeurIPS 2022 datasets track)", "frames + flow, several GB", "check its licence (unverified here)"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flo_round_trips() {
        let v: Vec<[f32; 2]> = (0..12).map(|i| [i as f32 * 0.25 - 1.0, -(i as f32) * 1.5]).collect();
        let bytes = write_flo(4, 3, &v);
        assert_eq!(read_flo(&bytes).unwrap(), (4, 3, v));
    }

    #[test]
    fn flo_errors_are_messages() {
        let mut bytes = write_flo(2, 2, &[[0.0; 2]; 4]);
        bytes[0] ^= 0xff;
        assert!(read_flo(&bytes).unwrap_err().contains("bad magic"));
        let short = write_flo(2, 2, &[[0.0; 2]; 3]);
        assert!(read_flo(&short).unwrap_err().contains("needs"));
        assert!(read_flo(&[1, 2]).is_err());
        let mut huge = write_flo(1, 1, &[[0.0; 2]]);
        huge[4..8].copy_from_slice(&i32::MAX.to_le_bytes());
        assert!(read_flo(&huge).unwrap_err().contains("bad size"));
    }

    #[test]
    fn manifest_round_trips() {
        let base = Path::new("D:/bench/clip");
        let frames: Vec<PathBuf> = (0..7).map(|i| base.join(format!("f{i:03}.png"))).collect();
        let set = prepare_clip(&frames, "clip", 1).unwrap();
        assert_eq!(set.items.len(), 3);
        let set2 = prepare_clip(&frames, "clip", 2).unwrap();
        assert_eq!(set2.items.len(), 4, "two triplets with two dropped frames each");
        let mut set = set;
        set.items.push(ItemRef {
            name: "p".into(),
            split: Split::Test,
            source: Source::FlowPair { a: base.join("a.png"), b: base.join("b.png"), flo: base.join("ab.flo") },
        });
        let m = to_manifest(&set, base);
        assert_eq!(m["triplets"][0]["a"], "f000.png");
        let back = from_manifest(&m, base).unwrap();
        assert_eq!(back.items, set.items);
        assert_eq!(back.clips, set.clips);
        assert!(prepare_clip(&frames[..2], "x", 1).is_err());
    }

    #[test]
    fn a_folder_without_a_set_names_the_layouts() {
        let dir = std::env::temp_dir().join(format!("ec-retime-bench-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let e = open_dir(&dir).unwrap_err();
        assert!(e.contains("bench.json") && e.contains("ATD-12K") && e.contains("AnimeRun"), "{e}");
        let _ = std::fs::remove_dir(&dir);
        assert!(open_dir(&dir.join("missing")).unwrap_err().contains("not found"));
    }

    #[test]
    fn synthetic_split_is_about_80_20() {
        let s = synthetic();
        let test = s.items.iter().filter(|i| i.split == Split::Test).count();
        assert!((4..=14).contains(&test), "{test} test scenes of {}", s.items.len());
    }
}
