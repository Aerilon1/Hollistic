//! Remove Background's worker commands (SAM 2.1 through ONNX Runtime).
//!
//! - `cutoutEmbed` ([`CutoutEmbedParams`]): the image encoder on one frame (stretched to 1024²,
//!   as SAM 2's predictor does). It writes the embedding as two files the host stores
//!   (`embedding`: the top-level features `256 × 64 × 64`; `highRes`: `32 × 256 × 256` then
//!   `64 × 128 × 128`; float32 little-endian) and keeps it by `key` for the decodes that follow.
//! - `cutoutDecode` ([`CutoutDecodeParams`]): the prompt encoder and mask decoder on an
//!   embedding (kept by `key`, else read from the two files) with points and boxes in the
//!   frame's pixels and optionally the previous low-resolution logits; it writes the mask (u8,
//!   0-255 = the object's probability, at the frame's aspect with a 1024 long side) and the
//!   chosen token's `256 × 256` low-resolution logits (float32), for the next correction.
//!
//! A decode whose embedding the worker no longer holds and that came without files answers
//! `miss`: the host sends them again.
//!
//! `cutoutPropagate` ([`CutoutPropagateParams`]): an object carried from an anchor
//! through the following (or preceding) frames with SAM 2.1's memory, each frame's mask streamed
//! as a `progress` event ([`CutoutFrameOut`] in its `cutout` field) as it is made.

use serde::{Deserialize, Serialize};

use super::is_false;

/// The SAM 2.1 sizes Remove Background runs (Quality ▸ Best, Fast).
pub const CUTOUT_MODELS: &[&str] = &["sam2.1-base-plus", "sam2.1-tiny"];

/// The memory graphs `cutoutPropagate` needs, per model (frame-weights relative,
/// as the worker's registry names them: the memory encoder, then the float16 memory attention).
/// The host's quick look whether a model's passes run on it or on the prompt-carried fallback.
pub const CUTOUT_MEMORY_FILES: &[(&str, [(&str, &str); 2])] = &[
    (
        "sam2.1-base-plus",
        [
            ("sam2.1-base-plus-memory-encoder", "sam2/base_plus-memory_encoder.onnx"),
            ("sam2.1-base-plus-memory-attention", "sam2/base_plus-memory_attention-fp16.onnx"),
        ],
    ),
    (
        "sam2.1-tiny",
        [("sam2.1-tiny-memory-encoder", "sam2/tiny-memory_encoder.onnx"), ("sam2.1-tiny-memory-attention", "sam2/tiny-memory_attention-fp16.onnx")],
    ),
];

/// The image encoder and the decoder each model's `cutoutEmbed` / `cutoutDecode` run
/// (as [`CUTOUT_MEMORY_FILES`]): the host's quick look whether Roto Brush 4.0 can run on it.
pub const CUTOUT_FILES: &[(&str, [(&str, &str); 2])] = &[
    ("sam2.1-base-plus", [("sam2.1-base-plus-encoder", "sam2/base_plus-encoder-fp16.onnx"), ("sam2.1-base-plus-decoder", "sam2/base_plus-decoder.onnx")]),
    ("sam2.1-tiny", [("sam2.1-tiny-encoder", "sam2/tiny-encoder-fp16.onnx"), ("sam2.1-tiny-decoder", "sam2/tiny-decoder.onnx")]),
];

/// The model `cutoutEmbed` / `cutoutDecode` run when none is named (Hollistic: Tiny, the one AI
/// Add-ons installs and the one a 6 GB card runs well; Base+ is asked for by name).
pub const DEFAULT_CUTOUT_MODEL: &str = "sam2.1-tiny";

/// The long side of a decoded mask.
pub const CUTOUT_MASK_SIDE: u32 = 1024;

/// The side of the low-resolution logits.
pub const CUTOUT_LOW_SIDE: u32 = 256;

/// Values in an embedding file (`256 × 64 × 64`).
pub const EMBEDDING_VALUES: usize = 256 * 64 * 64;

/// Values in a high-resolution file (`32 × 256 × 256 + 64 × 128 × 128`).
pub const HIGH_RES_VALUES: usize = 32 * 256 * 256 + 64 * 128 * 128;

/// `cutoutEmbed`: the image encoder on one packed frame (float16 RGB, as `depth` sends them).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
// Every field defaults (the worker refuses empty file names with a clear error).
#[serde(rename_all = "camelCase", default)]
pub struct CutoutEmbedParams {
    /// One of [`CUTOUT_MODELS`] (absent: [`DEFAULT_CUTOUT_MODEL`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub width: u32,
    pub height: u32,
    /// The frame file (`width × height × 3` float16).
    pub frame: String,
    /// The embedding file to write (float32, [`EMBEDDING_VALUES`]).
    pub embedding: String,
    /// The high-resolution features file to write (float32, [`HIGH_RES_VALUES`]).
    pub high_res: String,
    /// The host's key for this embedding: the worker keeps it for decodes by key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<u64>,
    /// The encoder's input side (absent: 1024, the only size the exports take).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u32>,
}

/// `cutoutEmbed`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutEmbedReply {
    pub embedding: String,
    pub high_res: String,
    /// The frame's size (what decode coordinates refer to).
    pub width: u32,
    pub height: u32,
    /// The registry id of the encoder.
    pub model: String,
    pub provider: String,
    pub ms: f64,
}

/// A point prompt in the frame's pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutPoint {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// `cutoutDecode`: a mask from prompts on an embedding.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
// Every field defaults (the worker refuses empty file names with a clear error).
#[serde(rename_all = "camelCase", default)]
pub struct CutoutDecodeParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The frame's size (the prompts' coordinate space).
    pub width: u32,
    pub height: u32,
    /// The embedding kept by `cutoutEmbed` under this key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<u64>,
    /// The embedding files (used when the key isn't kept; then kept under `key`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_res: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<CutoutPoint>,
    /// Boxes `[x0, y0, x1, y1]` (frame pixels); the first is the decoder's box prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<[f32; 4]>,
    /// The previous decode's low-resolution logits (float32 `256 × 256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_input: Option<String>,
    /// Pick the best of the three multimask tokens (absent: SAM 2's rule, one prompt point or none;
    /// a box is two, its corners).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimask: Option<bool>,
    /// The mask file to write (u8).
    pub mask: String,
    /// The low-resolution logits file to write (float32).
    pub logits: String,
}

/// `cutoutDecode`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutDecodeReply {
    /// The mask file written (empty with `miss`).
    pub mask: String,
    pub mask_width: u32,
    pub mask_height: u32,
    pub logits: String,
    /// The chosen token's predicted IoU.
    pub iou: f32,
    /// > 0: the object appears.
    pub object_score: f32,
    /// The embedding wasn't kept and no files came: send them.
    #[serde(skip_serializing_if = "is_false")]
    pub miss: bool,
    pub model: String,
    pub provider: String,
    pub ms: f64,
}

// ---------------------------------------------------------------- propagation

/// Which way a [`CutoutPropagateParams`] pass tracks from its seed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CutoutDirection {
    /// Later source frames (the frames' indices grow).
    #[default]
    Forward,
    /// Earlier source frames.
    Backward,
}

/// A frame as `cutoutPropagate` takes it: its embedding kept by `key`, else read
/// from `embedding` / `highRes`, else computed from `frame` (then written to `embedding` /
/// `highRes` when they are named, for the host's cache).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutFrameIn {
    /// The source frame's index.
    pub index: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<u64>,
    /// The packed frame (`width × height × 3` float16), when its embedding has to be computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub embedding: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub high_res: String,
    /// The mask file to write (u8, [`mask_size`]); unused for the seed.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub mask: String,
}

/// The anchor a pass starts from: its frame and its prompts (frame pixels).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutSeed {
    pub frame: CutoutFrameIn,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<CutoutPoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<[f32; 4]>,
    /// The anchor's low-resolution logits (float32 `256 × 256`): its mask prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_input: Option<String>,
}

/// `cutoutPropagate`: one object carried from an anchor through `frames` with SAM
/// 2.1's memory (the conditioning anchor plus the last six frames, up to 16 object pointers). The
/// worker keeps the memory bank under `pass`, so a long pass goes in chunks: the first request
/// names the `seed`, the next ones continue without it (a pass the worker no longer holds answers
/// `miss`: the host starts it again from the seed).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutPropagateParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The frames' size (the prompts' coordinate space, the masks' aspect).
    pub width: u32,
    pub height: u32,
    /// The host's key of the pass (its memory bank).
    pub pass: u64,
    pub direction: CutoutDirection,
    /// The clip's length (the object pointers' positions are normalised by `min(n, 16) − 1`);
    /// absent: 16.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_frames: Option<u32>,
    /// The anchor (a new pass); absent: continue the pass kept under `pass`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<CutoutSeed>,
    /// The frames to track, in order, each one step further from the seed than the last.
    pub frames: Vec<CutoutFrameIn>,
}

/// One tracked frame of a `cutoutPropagate` pass, streamed as a `progress` event's
/// `cutout` field as it is made and listed again in the reply.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutFrameOut {
    pub index: i64,
    /// The mask file written (u8, `maskWidth × maskHeight`).
    pub mask: String,
    pub mask_width: u32,
    pub mask_height: u32,
    /// The chosen token's predicted IoU.
    pub iou: f32,
    /// The object isn't visible on the frame (its score ≤ 0).
    #[serde(skip_serializing_if = "is_false")]
    pub occluded: bool,
    /// The frame's embedding was computed (and written to its files when they were named).
    #[serde(skip_serializing_if = "is_false")]
    pub embedded: bool,
}

/// `cutoutPropagate`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutoutPropagateReply {
    pub frames: Vec<CutoutFrameOut>,
    /// The pass isn't kept (a continuation after a worker restart): nothing ran; send the seed.
    #[serde(skip_serializing_if = "is_false")]
    pub miss: bool,
    pub model: String,
    pub provider: String,
    pub ms: f64,
}

/// A decoded mask's size for a `width × height` frame: the frame's aspect, long side
/// [`CUTOUT_MASK_SIDE`] (at least 1 px each way).
pub fn mask_size(width: u32, height: u32) -> (u32, u32) {
    let (w, h) = (width.max(1) as f64, height.max(1) as f64);
    let k = f64::from(CUTOUT_MASK_SIDE) / w.max(h);
    (((w * k).round() as u32).max(1), ((h * k).round() as u32).max(1))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use serde_json::json;

    use super::*;
    use crate::{Command, Message, Request};

    fn round_trip(m: &Message) -> Message {
        Message::parse(&m.to_line().unwrap()).unwrap()
    }

    #[test]
    fn cutout_requests_round_trip_and_optional_fields_stay_off_the_wire() {
        let e = CutoutEmbedParams { width: 8, height: 4, frame: "f".into(), embedding: "e".into(), high_res: "h".into(), ..Default::default() };
        let line = Message::Request(Request::new(2, Command::CutoutEmbed(e.clone()))).to_line().unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v, json!({"id": 2, "cmd": "cutoutEmbed", "width": 8, "height": 4, "frame": "f", "embedding": "e", "highRes": "h"}));
        let full = CutoutEmbedParams { model: Some("sam2.1-tiny".into()), key: Some(u64::MAX), size: Some(1024), ..e };
        let m = Message::Request(Request::new(2, Command::CutoutEmbed(full)));
        assert_eq!(round_trip(&m), m);
        let d = CutoutDecodeParams {
            width: 8,
            height: 4,
            key: Some(3),
            points: vec![CutoutPoint { x: 1.0, y: 2.0, positive: true }],
            mask: "m".into(),
            logits: "l".into(),
            ..Default::default()
        };
        let v: serde_json::Value = serde_json::from_str(&Message::Request(Request::new(4, Command::CutoutDecode(d.clone()))).to_line().unwrap()).unwrap();
        assert_eq!(
            v,
            json!({"id": 4, "cmd": "cutoutDecode", "width": 8, "height": 4, "key": 3, "points": [{"x": 1.0, "y": 2.0, "positive": true}], "mask": "m", "logits": "l"})
        );
        let full = CutoutDecodeParams {
            model: Some("sam2.1-base-plus".into()),
            embedding: Some("e".into()),
            high_res: Some("h".into()),
            boxes: vec![[0.0, 0.0, 4.0, 4.0]],
            mask_input: Some("p".into()),
            multimask: Some(false),
            ..d
        };
        let m = Message::Request(Request::new(4, Command::CutoutDecode(full)));
        assert_eq!(round_trip(&m), m);
        assert_eq!(Command::CutoutDecode(CutoutDecodeParams::default()).family(), crate::Family::Vision);
        // Replies: `miss` only when true; an older or partial reply reads with defaults.
        let r = CutoutDecodeReply { mask: "m".into(), mask_width: 1024, mask_height: 512, iou: 0.9, ..Default::default() };
        assert!(serde_json::to_value(&r).unwrap().get("miss").is_none());
        let miss: CutoutDecodeReply = serde_json::from_value(json!({"miss": true, "later": 1})).unwrap();
        assert!(miss.miss && miss.mask.is_empty());
    }

    #[test]
    fn mask_sizes_keep_the_frames_aspect() {
        assert_eq!(mask_size(1920, 1080), (1024, 576));
        assert_eq!(mask_size(1080, 1920), (576, 1024));
        assert_eq!(mask_size(256, 256), (1024, 1024));
        assert_eq!(mask_size(0, 0), (1024, 1024));
        assert_eq!(mask_size(100_000, 1), (1024, 1));
    }
}
