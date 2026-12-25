//! Which source frame a layer shows, and the stable keys built from it. Remove Background
//! keys its masks by it; the hosts build [`SourceFrame`]s with [`KeyHasher`] and [`fold`]. (It was
//! part of the depth library, which Hollistic removed with the depth maps.)

/// The stable key and hasher (re-exported for hosts building [`SourceFrame`]s).
pub use effectcraft_cachestore::{Key, KeyHasher};

/// Which source frame a layer shows ([`crate::EffectHost::source_frame`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceFrame {
    /// The source's identity, stable across builds. Footage: the file (path, size and modified
    /// time; a sequence: its paths and count), the interpretation that changes pixels before
    /// effects and the project's working space; never the item id, so two items of one file
    /// share entries. A precomp: the comp item id (its frames' content is in `frame`).
    pub source: u64,
    /// The source frame: the file frame (after duplicate removal; a field with Separate Fields;
    /// 0 for a still) or the precomp's nested frame.
    pub index: i64,
    /// This frame's identity: `(source, index)` for a movie, the frame file's stamp for a
    /// sequence, the content digest of the nested render at Full for a precomp (held drawings
    /// share it).
    pub frame: u64,
    /// The source frame's size in pixels.
    pub size: (u32, u32),
    /// A precomp's nested frame.
    pub comp: bool,
    /// Source frames there are (`index` runs 0 … `frames − 1`); 1 for a still.
    pub frames: i64,
    /// The pixels are linear light (Linearize Working Space): a model sees them sRGB-encoded.
    pub linear: bool,
    /// The managed working space (`None`: unmanaged): what Remove Background's models
    /// see the frames converted from ([`SourceFrame::model_space`]).
    pub space: Option<effectcraft_color::ColorSpace>,
}

impl SourceFrame {
    /// The space the frame's pixels are in, for [`crate::ai_matte::model_frame`].
    pub fn model_space(&self) -> crate::ai_matte::ModelSpace {
        crate::ai_matte::ModelSpace { space: self.space, linear: self.linear }
    }
}

/// A stable 64-bit hash for [`SourceFrame`] fields (hosts build them with it).
pub fn fold(k: Key) -> u64 {
    (k.0 as u64) ^ ((k.0 >> 64) as u64)
}
