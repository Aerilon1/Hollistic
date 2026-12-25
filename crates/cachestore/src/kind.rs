//! The named cache kinds: id (a `cache.json` key and a folder name), label, default floor.

use std::path::PathBuf;

/// One GiB (the "GB" of every size this crate shows or reads).
pub const GIB: u64 = 1 << 30;
/// One MiB.
pub const MIB: u64 = 1 << 20;

/// A regenerable cache. New kinds are appended; ids never change (they are `cache.json` keys and
/// folder names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// The render disk cache (`effectcraft-render`'s `DiskCache`; adapter).
    Render,
    /// Conformed audio (`media`'s pool; adapter).
    ConformedAudio,
    /// Waveform peaks (adapter).
    Peaks,
    /// Transcripts (adapter).
    Transcripts,
    Depth,
    Upscale,
    Flow,
    Drawings,
    Thumbs,
    ProcessedAudio,
    CutoutMasks,
    CutoutEmbeddings,
    /// Job scratch folders (`jobs.rs`): live jobs are never evicted.
    Jobs,
}

/// How a kind's payloads are stored (a label: the bytes are the caller's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    F16,
    U16,
    I16,
    U8,
    Json,
}

/// What a kind is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindInfo {
    /// English name for the Storage tab.
    pub label: &'static str,
    /// Stored by this crate under `<root>\ai\<id>\` (otherwise an adapter kind whose files stay
    /// where upstream puts them).
    pub generic: bool,
    /// Can be rebuilt from the project and its sources (purge and eviction may delete it).
    pub regenerable: bool,
    pub precision: Precision,
    /// Bytes kept even under pressure (overridden by `cache.json`).
    pub default_floor: u64,
}

impl Kind {
    /// Every kind, in id order (append only).
    pub const ALL: [Kind; 13] = [
        Kind::Render,
        Kind::ConformedAudio,
        Kind::Peaks,
        Kind::Transcripts,
        Kind::Depth,
        Kind::Upscale,
        Kind::Flow,
        Kind::Drawings,
        Kind::Thumbs,
        Kind::ProcessedAudio,
        Kind::CutoutMasks,
        Kind::CutoutEmbeddings,
        Kind::Jobs,
    ];

    /// The stable id (camelCase).
    pub fn id(self) -> &'static str {
        match self {
            Kind::Render => "render",
            Kind::ConformedAudio => "conformedAudio",
            Kind::Peaks => "peaks",
            Kind::Transcripts => "transcripts",
            Kind::Depth => "depth",
            Kind::Upscale => "upscale",
            Kind::Flow => "flow",
            Kind::Drawings => "drawings",
            Kind::Thumbs => "thumbs",
            Kind::ProcessedAudio => "processedAudio",
            Kind::CutoutMasks => "cutoutMasks",
            Kind::CutoutEmbeddings => "cutoutEmbeddings",
            Kind::Jobs => "jobs",
        }
    }

    pub fn from_id(id: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.id() == id)
    }

    pub fn info(self) -> KindInfo {
        use Precision::*;
        let (label, generic, regenerable, precision, default_floor) = match self {
            // The render cache holds 8-bit frames and exact f32 layer buffers.
            Kind::Render => ("Render cache", false, true, F32, 20 * GIB),
            // Pinned by the open project, so no floor.
            Kind::ConformedAudio => ("Conformed audio", false, true, F32, 0),
            Kind::Peaks => ("Waveform peaks", false, true, F32, 256 * MIB),
            Kind::Transcripts => ("Transcripts", false, true, Json, 256 * MIB),
            Kind::Depth => ("Depth maps", true, true, U16, 2 * GIB),
            Kind::Upscale => ("Upscaled frames", true, true, F16, 2 * GIB),
            // Fixed point from `crates/flow`.
            Kind::Flow => ("Optical flow", true, true, I16, 4 * GIB),
            Kind::Drawings => ("Drawings", true, true, Json, 256 * MIB),
            Kind::Thumbs => ("Thumbnails", true, true, U8, GIB),
            // f16 isn't lossless for an exported mix; pinned by the project.
            Kind::ProcessedAudio => ("Processed audio", true, true, F32, 0),
            Kind::CutoutMasks => ("Cutout masks", true, true, U8, GIB),
            Kind::CutoutEmbeddings => ("Cutout embeddings", true, true, F16, 8 * GIB),
            // Scratch of running jobs: nominal precision, never regenerable, never evicted live.
            Kind::Jobs => ("Job scratch", true, false, F32, 0),
        };
        KindInfo { label, generic, regenerable, precision, default_floor }
    }

    /// What Edit ▸ Purge ▸ AI Caches... (`cache.purge`'s default) takes: the
    /// kinds under `ai\` and the transcripts. The render cache, conformed audio and waveform
    /// peaks are the editor's own caches (Edit ▸ Purge ▸ All Disk Cache...).
    pub fn is_ai(self) -> bool {
        self.info().generic || self == Kind::Transcripts
    }

    /// The kind's folder relative to the cache root (`ai\<id>`), for generic kinds only.
    pub fn folder(self) -> Option<PathBuf> {
        self.info().generic.then(|| PathBuf::from("ai").join(self.id()))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    #[test]
    fn kind_ids_are_stable() {
        let ids: Vec<&str> = Kind::ALL.iter().map(|k| k.id()).collect();
        assert_eq!(
            ids,
            [
                "render",
                "conformedAudio",
                "peaks",
                "transcripts",
                "depth",
                "upscale",
                "flow",
                "drawings",
                "thumbs",
                "processedAudio",
                "cutoutMasks",
                "cutoutEmbeddings",
                "jobs"
            ]
        );
        for k in Kind::ALL {
            assert_eq!(Kind::from_id(k.id()), Some(k));
        }
        assert_eq!(Kind::from_id("Depth"), None);
        // The first four are adapter kinds; everything after them lives under `ai\`.
        for k in &Kind::ALL[..4] {
            assert!(!k.info().generic, "{k:?}");
            assert_eq!(k.folder(), None);
        }
        // No two folders collide (NTFS is case-insensitive), and none is an existing folder name.
        let folders: Vec<String> = Kind::ALL.iter().filter_map(|k| k.folder()).map(|f| f.to_string_lossy().to_lowercase()).collect();
        assert_eq!(folders.len(), 9);
        for (i, a) in folders.iter().enumerate() {
            assert!(a.starts_with("ai"), "{a}");
            assert!(folders[i + 1..].iter().all(|b| b != a), "{a} collides");
        }
        for taken in ["Conformed Audio", "Media Cache", "effectcraft-fill", "effectcraft-tts", "Depth", "transcripts"] {
            let taken = taken.to_lowercase();
            assert!(folders.iter().all(|f| *f != taken), "{taken}");
            // Generic kinds live under `ai\`, so an id may equal a root-level name (`depth` vs
            // upstream's `Depth`); only the `ai` folder itself sits next to them.
            assert_ne!(taken, "ai");
        }
    }

    #[test]
    fn precisions_and_floors() {
        assert_eq!(Kind::Depth.info().precision, Precision::U16);
        assert_eq!(Kind::Upscale.info().precision, Precision::F16);
        assert_eq!(Kind::Flow.info().precision, Precision::I16);
        assert_eq!(Kind::Drawings.info().precision, Precision::Json);
        assert_eq!(Kind::Thumbs.info().precision, Precision::U8);
        assert_eq!(Kind::ProcessedAudio.info().precision, Precision::F32);
        assert_eq!(Kind::CutoutMasks.info().precision, Precision::U8);
        assert_eq!(Kind::CutoutEmbeddings.info().precision, Precision::F16);
        assert_eq!(Kind::Render.info().default_floor, 20 * GIB);
        assert_eq!(Kind::CutoutEmbeddings.info().default_floor, 8 * GIB);
        assert_eq!(Kind::Jobs.info().default_floor, 0);
        assert!(!Kind::Jobs.info().regenerable);
    }
}
