//! `effectcraft-cli models manifest / copy`: which registry files each AI feature
//! needs on a card with `--vram` GB (the default variant, not every variant), whether they are
//! here, and a copy of just those into one folder laid out for another PC's models folder
//! (frame weights under `frame-weights\`, which the worker also searches).
//!
//! The data is the worker's `check` reply (id, file, size, SHA-256, where it was found) and
//! [`super::system::feature_specs`]' model sets. Pure functions: the tests give them fake replies.
//! A copy reads only files the reply found inside its models or frame weights folder, writes only
//! the registry's relative paths under the destination, and checks size and SHA-256.

use std::path::{Component, Path, PathBuf};

use effectcraft_ml_protocol::{CheckReply, ModelStatus};
use serde_json::{Value, json};

use super::system::feature_specs;
use super::{file_sha256, format_size};

const GIB: u64 = 1 << 30;
/// The folder frame weights go to inside the destination (the worker searches it).
pub const FRAME_WEIGHTS: &str = "frame-weights";

/// The features, in [`feature_specs`]' order: the name `--features` takes, then the table's name.
pub const FEATURES: [(&str, &str); 7] = [
    ("captions", "Auto Captions"),
    ("isolation", "Voice Isolation"),
    ("enhance", "Speech Enhance"),
    ("interpolation", "Interpolation"),
    ("upscale", "Upscale"),
    ("cutout", "Cutout"),
    ("cuts", "Scene Cuts"),
];

/// One registry file a feature needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRow {
    pub id: String,
    /// Path relative to its folder (`/`-separated).
    pub file: String,
    /// Where it goes under a models folder: `file`, or `frame-weights/<file>`.
    pub dest: String,
    pub frame_weights: bool,
    pub size: u64,
    pub sha256: String,
    pub present: bool,
    /// No download source: installed by hand.
    pub manual: bool,
    /// The file here (when present).
    pub source: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureRow {
    pub slug: &'static str,
    pub feature: &'static str,
    /// The registry id of the variant's main file.
    pub variant: String,
    pub files: Vec<FileRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub vram: Option<u64>,
    pub features: Vec<FeatureRow>,
    pub models_dir: Option<PathBuf>,
    pub frame_weights_dir: Option<PathBuf>,
}

/// The registry id whose set is a feature's default on a card with `vram` bytes (`None`: the
/// feature's first set).
fn default_marker(slug: &str, _vram: Option<u64>) -> Option<&'static str> {
    match slug {
        "captions" => Some("whisper-large-v3-turbo"),
        "interpolation" => Some("rife4.25-fp16"),
        "upscale" => Some("compact-fp16"),
        "cuts" => Some("maxxvit-fp16"),
        _ => None,
    }
}

fn row(id: &str, models: &[ModelStatus]) -> FileRow {
    match models.iter().find(|m| m.id == id) {
        Some(m) => FileRow {
            id: m.id.clone(),
            file: m.file.clone(),
            dest: if m.frame_weights { format!("{FRAME_WEIGHTS}/{}", m.file) } else { m.file.clone() },
            frame_weights: m.frame_weights,
            size: m.size,
            sha256: m.sha256.clone(),
            present: m.present,
            manual: m.manual,
            source: m.path.as_ref().filter(|_| m.present).map(PathBuf::from),
        },
        // Not in the worker's registry: reported as missing.
        None => FileRow {
            id: id.into(),
            file: String::new(),
            dest: String::new(),
            frame_weights: false,
            size: 0,
            sha256: String::new(),
            present: false,
            manual: false,
            source: None,
        },
    }
}

/// The manifest of `only` (slugs; empty: every feature) on a card with `vram` bytes.
pub fn manifest(reply: &CheckReply, vram: Option<u64>, only: &[String]) -> Result<Manifest, String> {
    for o in only {
        if !FEATURES.iter().any(|(s, _)| s == o) {
            let all: Vec<&str> = FEATURES.iter().map(|(s, _)| *s).collect();
            return Err(format!("unknown feature \"{o}\" (known: {})", all.join(", ")));
        }
    }
    let mut features = Vec::new();
    for ((_, _, sets), (slug, feature)) in feature_specs().iter().zip(FEATURES) {
        if !only.is_empty() && !only.iter().any(|o| o == slug) {
            continue;
        }
        let marker = default_marker(slug, vram);
        let set = marker.and_then(|m| sets.iter().find(|s| s.first().is_some_and(|f| f == m))).or(sets.first());
        let Some(set) = set else { continue };
        let mut ids = set.clone();
        // Remove Background's propagation runs on the same model's memory graphs
        // (installed by hand): without them the other PC only falls back.
        if slug == "cutout" {
            let model = effectcraft_ml_protocol::CUTOUT_FILES.iter().find(|(_, f)| set.first().is_some_and(|s| s == f[0].0)).map(|(m, _)| *m);
            let memory = effectcraft_ml_protocol::CUTOUT_MEMORY_FILES.iter().filter(|(m, _)| Some(*m) == model);
            ids.extend(memory.flat_map(|(_, f)| f.iter().map(|(id, _)| id.to_string())));
        }
        features.push(FeatureRow {
            slug,
            feature,
            variant: set.first().cloned().unwrap_or_default(),
            files: ids.iter().map(|id| row(id, &reply.models)).collect(),
        });
    }
    Ok(Manifest {
        vram,
        features,
        models_dir: reply.models_dir.as_ref().map(PathBuf::from),
        frame_weights_dir: reply.frame_weights_dir.as_ref().map(PathBuf::from),
    })
}

impl Manifest {
    /// Every distinct file (by destination), in order.
    pub fn files(&self) -> Vec<&FileRow> {
        let mut seen = std::collections::HashSet::new();
        self.features.iter().flat_map(|f| f.files.iter()).filter(|f| seen.insert(f.dest.clone() + &f.id)).collect()
    }
    /// Bytes of the distinct files that are here.
    pub fn bytes_present(&self) -> u64 {
        self.files().iter().filter(|f| f.present).map(|f| f.size).sum()
    }
    pub fn missing(&self) -> Vec<&FileRow> {
        self.files().into_iter().filter(|f| !f.present).collect()
    }

    pub fn text(&self) -> String {
        let mut out = match self.vram {
            Some(v) => format!("Models for a card with {:.1} GB of video memory\n", v as f64 / GIB as f64),
            None => "Models (video memory unknown: the large variants)\n".to_string(),
        };
        for f in &self.features {
            out.push_str(&format!("\n{} ({})\n", f.feature, f.variant));
            for r in &f.files {
                let state = match (r.present, r.manual) {
                    (true, _) => "here",
                    (false, true) => "MISSING (manual: no download)",
                    (false, false) => "MISSING (downloadable)",
                };
                out.push_str(&format!("  {:<44} {:>9}  {}\n", r.id, format_size(r.size), state));
            }
        }
        out.push_str(&format!(
            "\nTotal here: {} in {} files; {} missing\n",
            format_size(self.bytes_present()),
            self.files().iter().filter(|f| f.present).count(),
            self.missing().len()
        ));
        out
    }

    pub fn to_json(&self) -> Value {
        json!({
            "vramBytes": self.vram,
            "modelsDir": self.models_dir.as_ref().map(|p| p.display().to_string()),
            "frameWeightsDir": self.frame_weights_dir.as_ref().map(|p| p.display().to_string()),
            "totalBytes": self.bytes_present(),
            "missing": self.missing().len(),
            "features": self.features.iter().map(|f| json!({
                "slug": f.slug, "feature": f.feature, "variant": f.variant,
                "files": f.files.iter().map(|r| json!({
                    "id": r.id, "path": r.dest, "frameWeights": r.frame_weights, "size": r.size,
                    "sha256": r.sha256, "present": r.present, "manual": r.manual,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }
}

/// `rel` as a plain relative path (no `..`, no root, no drive).
fn safe_relative(rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    (!rel.is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))).then(|| p.to_path_buf())
}

/// `p` is inside `dir` and climbs out of nothing.
fn inside(p: &Path, dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| p.starts_with(d) && !p.components().any(|c| matches!(c, Component::ParentDir)))
}

/// `p` made absolute with its nearest existing ancestor's symlinks and
/// junctions resolved (`canonicalize`), the rest appended as written.
fn resolved(p: &Path) -> PathBuf {
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let mut tail = Vec::new();
    let mut cur = abs.as_path();
    loop {
        if let Ok(c) = std::fs::canonicalize(cur) {
            return tail.iter().rev().fold(c, |acc, part| acc.join(part));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                cur = parent;
            }
            _ => return abs,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CopyReport {
    pub copied: usize,
    /// Already there with the right size and SHA-256.
    pub skipped: usize,
    pub bytes: u64,
}

/// Copy the manifest's present files into `to` (created). Refuses first when a file is missing,
/// has no registry SHA-256, or was found outside the models / frame weights folders; then checks
/// each copy's size and SHA-256 (a bad copy is deleted and reported). `say` gets progress lines.
pub fn copy(m: &Manifest, to: &Path, say: &mut dyn FnMut(&str)) -> Result<CopyReport, String> {
    let files = m.files();
    let missing: Vec<&str> = files.iter().filter(|f| !f.present).map(|f| f.id.as_str()).collect();
    if !missing.is_empty() {
        return Err(format!("not copying: {} file(s) are missing here: {}", missing.len(), missing.join(", ")));
    }
    // Never into the folders the files are read from (junctions resolved).
    let target = resolved(to);
    if let Some(dir) = [m.models_dir.as_deref(), m.frame_weights_dir.as_deref()].into_iter().flatten().find(|d| target.starts_with(resolved(d))) {
        return Err(format!("not copying: {} is inside {}, the folder the files are read from; choose a folder outside it", to.display(), dir.display()));
    }
    let own_fw = m.models_dir.as_ref().map(|d| d.join(FRAME_WEIGHTS));
    let mut plan = Vec::new();
    for f in &files {
        let rel = safe_relative(&f.dest).ok_or_else(|| format!("{}: bad registry path {:?}", f.id, f.dest))?;
        let src = f.source.as_ref().ok_or_else(|| format!("{}: the worker did not say where it is", f.id))?;
        let ok = inside(src, m.models_dir.as_deref()) || inside(src, m.frame_weights_dir.as_deref()) || inside(src, own_fw.as_deref());
        if !ok {
            return Err(format!("{}: {} is outside the models and frame weights folders; not copied", f.id, src.display()));
        }
        if f.sha256.len() != 64 {
            return Err(format!("{}: the worker gave no SHA-256 (an older worker?)", f.id));
        }
        plan.push((*f, src, to.join(rel)));
    }
    let mut report = CopyReport::default();
    for (f, src, dest) in plan {
        let good = |p: &Path| std::fs::metadata(p).is_ok_and(|md| md.len() == f.size) && file_sha256(p).is_ok_and(|h| h.eq_ignore_ascii_case(&f.sha256));
        if dest.is_file() && good(&dest) {
            report.skipped += 1;
            say(&format!("{}: already there", f.dest));
            continue;
        }
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        say(&format!("copying {} ({})", f.dest, format_size(f.size)));
        let mut part = dest.clone().into_os_string();
        part.push(".part");
        let part = PathBuf::from(part);
        std::fs::copy(src, &part).map_err(|e| format!("{}: {e}", f.id))?;
        if !good(&part) {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{}: the copy's size or SHA-256 doesn't match the registry (is the source file damaged?)", f.id));
        }
        std::fs::rename(&part, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        report.copied += 1;
        report.bytes += f.size;
    }
    Ok(report)
}

/// `--vram` GB as bytes.
pub fn vram_bytes(gb: f64) -> Option<u64> {
    (gb.is_finite() && gb > 0.0 && gb < 1024.0).then_some((gb * GIB as f64) as u64)
}
