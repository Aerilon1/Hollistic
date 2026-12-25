//! The model registry: every model the worker can run, by id, with the file it lives in, its
//! SHA-256, size, licence and kind. Weights are never bundled and never moved: a model is
//! "present" when a file of the registry's size sits at its path under its folder (the models
//! folder, or the frame weights folder for frame-engine ONNX files).
//!
//! Built-in entries come from [`BUILTIN`] (later plans add theirs); `--registry <file.json>`
//! adds or replaces entries at run time (a JSON array of [`ModelSpec`]), for weights exported
//! locally and for tests.
//!
//! An entry may also name a file of PyTorch's hub cache (`torchHub`): when the
//! models folder doesn't have it, a file of the registry's size there is used in place, read
//! only (weights PyTorch already downloaded are not fetched or copied again).

use std::path::{Path, PathBuf};

use effectcraft_ml_protocol::ModelKind;
use serde::{Deserialize, Serialize};

use crate::config::Config;

/// Which folder a model's `file` is relative to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Base {
    /// `--models-dir` / `EFFECTCRAFT_MODELS_DIR`.
    #[default]
    Models,
    /// `--frame-weights-dir` / `EFFECTCRAFT_FRAME_WEIGHTS_DIR`.
    FrameWeights,
}

/// One registry entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSpec {
    /// Stable id (`[a-z0-9._-]`), used on the wire.
    pub id: String,
    /// Path relative to its folder, `/`-separated.
    pub file: String,
    /// Lowercase hex SHA-256 of the file.
    pub sha256: String,
    /// Size in bytes.
    pub size: u64,
    /// SPDX id or licence name of the weights.
    pub licence: String,
    pub kind: ModelKind,
    /// Where `download` fetches it: a full `http(s)://` URL, or a path relative to the weights
    /// mirror. `None`: not downloadable (installed by other means).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default)]
    pub base: Base,
    /// The file's name in PyTorch's hub cache (`<torch home>/hub/checkpoints/`),
    /// used read-only when the models folder doesn't have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torch_hub: Option<String>,
}

/// A built-in entry (the `const` form of [`ModelSpec`]).
#[derive(Clone, Copy)] // Entries built by macros are indexed out of arrays.
pub struct Builtin {
    pub id: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub licence: &'static str,
    pub kind: ModelKind,
    pub source: Option<&'static str>,
    pub base: Base,
    /// See [`ModelSpec::torch_hub`].
    pub torch_hub: Option<&'static str>,
}

impl Builtin {
    pub fn spec(&self) -> ModelSpec {
        ModelSpec {
            id: self.id.into(),
            file: self.file.into(),
            sha256: self.sha256.into(),
            size: self.size,
            licence: self.licence.into(),
            kind: self.kind,
            source: self.source.map(str::to_string),
            base: self.base,
            torch_hub: self.torch_hub.map(str::to_string),
        }
    }
}

/// One file of the Hugging Face `openai/whisper-<name>` repository as a registry
/// entry with id `whisper-<name><suffix>` at `whisper/<name>/<file>`.
macro_rules! whisper_file {
    ($name:literal, $suffix:literal, $file:literal, $kind:ident, $size:expr, $sha:literal) => {
        Builtin {
            id: concat!("whisper-", $name, $suffix),
            file: concat!("whisper/", $name, "/", $file),
            sha256: $sha,
            size: $size,
            licence: "MIT",
            kind: ModelKind::$kind,
            source: Some(concat!("https://huggingface.co/openai/whisper-", $name, "/resolve/main/", $file)),
            base: Base::Models,
            torch_hub: None,
        }
    };
}

/// One interpolation network as an ONNX file under the frame weights folder:
/// registry id `<file stem>`, file `<method>/<file stem>.onnx`, downloadable from the weights
/// mirror at the same relative path.
macro_rules! frame_onnx {
    ($method:literal, $stem:literal, $licence:literal, $size:expr, $sha:literal) => {
        Builtin {
            id: $stem,
            file: concat!($method, "/", $stem, ".onnx"),
            sha256: $sha,
            size: $size,
            licence: $licence,
            kind: ModelKind::Onnx,
            source: Some(concat!($method, "/", $stem, ".onnx")),
            base: Base::FrameWeights,
            torch_hub: None,
        }
    };
}

/// A restoration or upscaling export installed by hand under the frame weights
/// folder: registry id `<method>-<precision>`, file
/// `<method>/<method>-<precision>.onnx` (the paths `effectcraft-aibridge`'s quick look reads), no
/// download source (converted here, or from a host the project doesn't name).
macro_rules! restore_onnx {
    ($method:literal, $precision:literal, $licence:literal, $size:expr, $sha:literal) => {
        Builtin {
            id: concat!($method, "-", $precision),
            file: concat!($method, "/", $method, "-", $precision, ".onnx"),
            sha256: $sha,
            size: $size,
            licence: $licence,
            kind: ModelKind::Onnx,
            source: None,
            base: Base::FrameWeights,
            torch_hub: None,
        }
    };
    // The same id with another file name (`<method>/<method>-<file>.onnx`): a
    // re-export installed beside the file an older build pins, which stays until it is removed.
    ($method:literal, $precision:literal, file: $file:literal, $licence:literal, $size:expr, $sha:literal) => {
        Builtin {
            id: concat!($method, "-", $precision),
            file: concat!($method, "/", $method, "-", $file, ".onnx"),
            sha256: $sha,
            size: $size,
            licence: $licence,
            kind: ModelKind::Onnx,
            source: None,
            base: Base::FrameWeights,
            torch_hub: None,
        }
    };
}

/// A frame-analysis model file under the frame weights folder (`depth/…`, and the
/// matte and detection models' `segment/…`, `detect/…`) with its full public source.
macro_rules! depth_file {
    ($id:literal, $file:literal, $licence:literal, $size:expr, $sha:literal, $source:literal) => {
        Builtin {
            id: $id,
            file: $file,
            sha256: $sha,
            size: $size,
            licence: $licence,
            kind: ModelKind::Onnx,
            source: Some($source),
            base: Base::FrameWeights,
            torch_hub: None,
        }
    };
    // Depth model comparison — a file exported here, with no public download.
    ($id:literal, $file:literal, $licence:literal, $size:expr, $sha:literal) => {
        Builtin {
            id: $id,
            file: $file,
            sha256: $sha,
            size: $size,
            licence: $licence,
            kind: ModelKind::Onnx,
            source: None,
            base: Base::FrameWeights,
            torch_hub: None,
        }
    };
}

/// The models every worker knows. The speech (P2, P3) and frame (P4, P5) plans add their
/// entries here.
pub const BUILTIN: &[Builtin] = &[
    // Speaker embedding for `similarity` (speechbrain spkrec-ecapa-voxceleb).
    Builtin {
        id: crate::speech::ecapa::MODEL_ID,
        file: "quality_gate/ecapa/embedding_model.ckpt",
        sha256: "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
        size: 83_316_686,
        licence: "Apache-2.0",
        kind: ModelKind::TorchPickle,
        source: Some("https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt"),
        base: Base::Models,
        torch_hub: None,
    },
    // Whisper recognisers (`recognise`, `transcribe`): Hugging Face `openai/whisper-<name>`
    // `model.safetensors` + `tokenizer.json`, one folder per model (`whisper/<name>/`). Sizes and
    // SHA-256 from the Hugging Face file metadata (2026-10-10); `crate::speech::whisper::VARIANTS`
    // lists the same names.
    whisper_file!("large-v3-turbo", "", "model.safetensors", Safetensors, 1_617_824_864, "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"),
    whisper_file!("large-v3-turbo", "-tokenizer", "tokenizer.json", Tokenizer, 2_710_337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
    whisper_file!("large-v3", "", "model.safetensors", Safetensors, 3_087_130_976, "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"),
    whisper_file!("large-v3", "-tokenizer", "tokenizer.json", Tokenizer, 2_480_617, "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
    whisper_file!("medium", "", "model.safetensors", Safetensors, 3_055_544_304, "62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28"),
    whisper_file!("medium", "-tokenizer", "tokenizer.json", Tokenizer, 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    whisper_file!("small", "", "model.safetensors", Safetensors, 966_995_080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
    whisper_file!("small", "-tokenizer", "tokenizer.json", Tokenizer, 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    whisper_file!("base", "", "model.safetensors", Safetensors, 290_403_936, "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b"),
    whisper_file!("base", "-tokenizer", "tokenizer.json", Tokenizer, 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    whisper_file!("tiny", "", "model.safetensors", Safetensors, 151_061_672, "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"),
    whisper_file!("tiny", "-tokenizer", "tokenizer.json", Tokenizer, 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    // The MMS forced aligner (`align`): torchaudio's `MMS_FA` checkpoint, a
    // wav2vec2 CTC model over 28 romanised letters (Pratap et al., 2023; CC BY-NC 4.0 weights,
    // personal use), from the URL torchaudio downloads it from. PyTorch's hub cache keeps it as
    // `model.pt`; a copy there is used in place.
    Builtin {
        id: crate::speech::align::MODEL_ID,
        file: effectcraft_ml_protocol::ALIGNER_FILE, // The app checks the same file
        sha256: "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680",
        size: effectcraft_ml_protocol::ALIGNER_BYTES,
        licence: "CC-BY-NC-4.0",
        kind: ModelKind::TorchPickle,
        source: Some("https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"),
        base: Base::Models,
        torch_hub: Some(effectcraft_ml_protocol::ALIGNER_HUB_FILE),
    },
    // Frame interpolation (`interp`, `crate::vision::interp`): RIFE 4.22 (Practical-RIFE
    // weights, MIT) exported once from its `.pth` to ONNX (opset 17) with dynamic height/width:
    // inputs `img0`, `img1` (1×H×W×3, NHWC) and `timestep` (1×1×1×1), output `output`
    // (1×H×W×3, clamped at 0); the warps run in float32 in every export (ONNX Runtime's CUDA
    // GridSample is float32 only; a float16 one would run on the CPU). The flow pyramid scale is
    // part of the export (`-s0.5`, `-s2`; none: 1). Sizes and SHA-256 of the exported files
    // (2026-10-11).
    frame_onnx!("rife4.22", "rife4.22-fp16", "MIT", 19_959_950, "6eb52e2b389d7cd6ddd90da16c340c8edf942177c9a1dfb1d4e963a3aa166c2e"),
    frame_onnx!("rife4.22", "rife4.22-fp32", "MIT", 39_838_495, "b9d48c9347699e89d0d3f7bbe7fee257030a13358671fc2cf2457e533fc13c12"),
    frame_onnx!("rife4.22", "rife4.22-s0.5-fp16", "MIT", 19_960_798, "b487bb6f3e565e88d10c11cb117aa0af15135b8f096b7160cfb1e1f78b82783c"),
    frame_onnx!("rife4.22", "rife4.22-s0.5-fp32", "MIT", 39_839_347, "8a4facfeab202d66eba15a710a3bb4a7da3bdfbfeb90730306a185059d8cbf06"),
    frame_onnx!("rife4.22", "rife4.22-s2-fp16", "MIT", 19_960_050, "13595d9a3b2d1a20ad9d593a501fc2be0b17024cc158a179ba4a162df196c277"),
    // RIFE 4.25 (Practical-RIFE 4.25 weights, MIT; the default model): the same ONNX
    // contract as 4.22 above, exported with `model-export/export_rife.py` (which also reproduces the
    // 4.22 files bit for bit in float32) from the `rife425.pth` of the weights mirror.
    // Sizes and SHA-256 of the exported files (2026-10-11).
    frame_onnx!("rife4.25", "rife4.25-fp16", "MIT", 12_478_181, "d92ea2b7ff30ee1c45733431e8c593874dd82fea49619eae8ed755a4828b0716"),
    frame_onnx!("rife4.25", "rife4.25-fp32", "MIT", 24_868_613, "95df296cc3e469471fcd4762690582d0fd3cf7b8145dcb576be9957407fc8385"),
    frame_onnx!("rife4.25", "rife4.25-s0.5-fp16", "MIT", 12_478_181, "a538eb2190f66524a2a467c5e837b9cbd41feed7a3f0d7d673973ab63b772d71"),
    frame_onnx!("rife4.25", "rife4.25-s0.5-fp32", "MIT", 24_868_613, "7c36a9a64f90d21c1b7f5ce1f8a631f0611fca753d8c8ee72afac0cfe6f5849e"),
    frame_onnx!("rife4.25", "rife4.25-s2-fp16", "MIT", 12_478_181, "6e8a278900bab9c7b7b035327f7f0468b31ea39c9a4a9620996b9ff02a0f6d1e"),
    // Upscaling (`upscale`, `crate::vision::upscale`): Compact (SRVGG) 2×, the
    // AnimeJaNai HD V3 Sharp1 weights (CC BY-NC-SA 4.0, personal use) as a float16 ONNX
    // (opset 18, dynamic batch/height/width, input `input` 1×3×H×W, output 1×3×2H×2W clamped
    // to 0..1). The other methods (`span`, `cugan`, `rtmosr`, `animesr`) have no export
    // installed here: they are registered with `--registry` as `<method>-fp16` / `-fp32`.
    Builtin {
        id: "compact-fp16",
        file: effectcraft_ml_protocol::UPSCALE_FILES[0].1,
        sha256: "f4c39b6a5fbf4f576bc26c36df792344814b937052fb35a045b45ca67f6237b2",
        size: 1_211_575,
        licence: "CC-BY-NC-SA-4.0",
        kind: ModelKind::Onnx,
        // The byte-identical file of the VSGAN-tensorrt-docker "models" release (SHA-256
        // checked 2026-11-13), so it downloads without a weights mirror.
        source: Some(
            "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx",
        ),
        base: Base::FrameWeights,
        torch_hub: None,
    },
    // AI Restore and the upscalers: the Best / Fast picks of the v2 research,
    // installed by hand (`source: None`). Restoration: SCUNet (float32 only), DeH264 RealPLKSR and
    // SPAN, DeHalo Compact, Restormer defocus (exported here). Upscaling: 2xPublic RealPLKSR
    // (float32 only: its float16 export moved a few texture pixels), 4xBHI RealPLKSR (native 4×),
    // AnimeSharpV4 RCAN (the author's float16), AniSD RealPLKSR, VHS2HD (exported here), LiveAction
    // SPAN and AniSD SPAN (the authors' float32). Sizes and SHA-256 of the installed files.
    // 2xPublic stays float32 only: no float32-island split of a float16 export stays
    // within 0.01 of the float32 one on a textured frame on CUDA (the best, blocks 0-20 and the
    // residual stream in float32: 0.04, no memory saved; `vision::tests_memory::public_realplksr_fp16_matches_fp32`).
    // Its float32 file is the earlier re-export with the partial large-kernel conv as Split / Concat
    // instead of ScatterND (the same output, ~1.7× faster at 1080p), `public_realplksr-fp32sc.onnx`;
    // the earlier file (`-fp32.onnx`, 29 855 924 B, `ead4d332…`) stays for the builds that pin it.
    restore_onnx!("scunet", "fp32", "Apache-2.0", 73_930_995, "46bb093a8a9f9c2f21e1f54e736b8907c4e7af637c1e20064a5641ada1942fbb"),
    restore_onnx!("deh264_real", "fp16", "CC-BY-4.0", 14_810_014, "015e17db46e2d3d3f0626a71692093c815c09a188dad2da74419a5a7e22756ff"),
    restore_onnx!("deh264_span", "fp16", "not stated", 977_591, "eb53169febce716d732842b5b575b7d2666ed1a9f6a2c088ce6ea1dc2c985d24"),
    restore_onnx!("dehalo", "fp16", "WTFPL", 1_202_732, "1d88fd917f48286d9f0114139864510502af530ac4b00b17c51a953b194bde39"),
    // HurrDeblur SuperUltraCompact (light animation softness, 93 366 B), from the frame engine's model mirror: installed by hand.
    restore_onnx!("hurrdeblur", "fp16", "WTFPL", 93_366, "fd23ab8fb6caca51bcef545eba13baec683827b6b62b0667d69a693ddef63659"),
    restore_onnx!("restormer_defocus", "fp16", "MIT", 53_516_367, "6885f5f62d3ce8ddd8f732eea6ec8527b7ea4eaddccf4e82723369e9d892b77a"),
    restore_onnx!("restormer_defocus", "fp32", "MIT", 105_710_424, "95b4db4793a8af0d42eb58f003bd2a5b857c86e4dbc152e8c86f1e74e117efde"),
    restore_onnx!("public_realplksr", "fp32", file: "fp32sc", "Apache-2.0", 29_667_772, "dc88f0d4d81034e8ff35dba72cb48b1ace8647021e86ecbf39f26dc0fe4ac9dc"),
    restore_onnx!("bhi_realplksr", "fp16", "CC-BY-4.0", 15_189_526, "af37e679a1dafc84bcda0dbf5799dd582ebaa095838993d21e812af5ebb795ae"),
    restore_onnx!("bhi_realplksr", "fp32", "CC-BY-4.0", 29_969_392, "310563a8b82dfcccc3cc20352321acdb807127affca2f2940a27c8806a4c56ca"),
    restore_onnx!("animesharp4", "fp16", "CC-BY-NC-SA-4.0", 31_272_323, "75af72e9a5bcb3bd948f5f41b177998a65309f4cb10ff3eb6e5b917de1f25f47"),
    restore_onnx!("anisd_realplksr", "fp16", "not stated", 15_081_234, "1025f4bdfc9a5675508b7101e4328a84058a0144cd7ed9086b0d578b0a4cc5d0"),
    restore_onnx!("anisd_realplksr", "fp32", "not stated", 29_819_556, "cbcb7ebc37e086b5a16b81e8b6a55b8cbfdc386fbca7fdfd36b68206061bfefa"),
    restore_onnx!("vhs2hd", "fp16", "CC-BY-SA-4.0", 15_081_234, "f5c4c17d13138fb2612afd130bc3ad67aa97d48f35ab51ac9a9f5e299d4c240d"),
    restore_onnx!("vhs2hd", "fp32", "CC-BY-SA-4.0", 29_819_556, "b08e32e2cf2bd953e298cc5914659a56e2deb87627c3a5cb1931d60d835ce631"),
    restore_onnx!("liveaction_span", "fp32", "CC-BY-NC-SA-4.0", 1_654_748, "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc"),
    restore_onnx!("anisd_span", "fp32", "not stated", 1_656_315, "ec446acf6fde4a23a27625ef1102d72f41eba2c2f6a2e84a45848b986f08fedf"),
    // RealViformer ×4 (MIT): one recurrent step exported here (`export_realviformer.py`;
    // inputs cur / prev / feat, outputs out / feat_out), float32 only (SPyNet's GridSample is a float32
    // op on CUDA); within 1.7e-5 of the PyTorch model over 5-frame clips.
    restore_onnx!("realviformer", "fp32", "MIT", 23_955_921, "3970fa0d10c742680bc6c2d48003e6dcb1a9b988ffdd37163af191ad6bcee985"),
    // Scene cuts (`cuts`, `crate::vision::analyse`): styler00dollar's MaxxViT-v2
    // scene-change classifier (rmlp base, 224 px, float16 ONNX, opset 17), from its authors'
    // VSGAN-tensorrt-docker "models" release (BSD-3-Clause). Size and SHA-256 of the published
    // file (downloaded 2026-10-11).
    Builtin {
        id: "maxxvit-fp16",
        file: "maxxvit/sc_maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx",
        sha256: "f2e5d59d8b0376787b862f1b8e4c01d7dd27a82cd18e4db13f37d6a1fcf1dda7",
        size: 231_766_133,
        licence: "BSD-3-Clause",
        kind: ModelKind::Onnx,
        source: Some(
            "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/sc_maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx",
        ),
        base: Base::FrameWeights,
        torch_hub: None,
    },
    // FlowNetS (`dedup`, `crate::vision::flownets`): Clément Pinard's pretrained
    // FlowNetS (FlyingChairs, EPE 1.951; MIT), a legacy-format PyTorch checkpoint read with
    // Candle, from the Git LFS store of its repository (the LFS pointer's SHA-256 and size).
    Builtin {
        id: crate::vision::flownets::MODEL_ID,
        file: "flownets/flownets_EPE1.951.pth",
        sha256: "d98505dc749c35f0d4b4ce0536b4f64797ec22ea194a5f743af97dc3f778447d",
        size: 154_706_509,
        licence: "MIT",
        kind: ModelKind::TorchPickle,
        source: Some("https://media.githubusercontent.com/media/ClementPinard/FlowNetPytorch/master/weights/flownets_EPE1.951.pth"),
        base: Base::FrameWeights,
        torch_hub: None,
    },
    // Mattes (`segment`, `crate::vision::segment`): ISNet trained for animation
    // characters by SkyTNT's anime-segmentation (Apache-2.0), the ONNX export published in its
    // Hugging Face repository (fixed input `img` 1×3×1024×1024 RGB 0..1, output `mask`
    // 1×1×1024×1024). Size and SHA-256 as published (the LFS id).
    depth_file!(
        "isnet-anime-fp32",
        "segment/isnetis.onnx",
        "Apache-2.0",
        176_069_933,
        "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99",
        "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx"
    ),
    // Object detection (`detect`, `crate::vision::detect`): YOLOv9 S (COCO, M and C are gone;
    // the authors' converted weights; GPL-3.0, personal use) as ONNX exports published by
    // Mobilint (input `input` N×3×640×640 RGB 0..1, output N×84×8400 raw: no suppression inside).
    // Sizes and SHA-256 as published (the LFS ids).
    depth_file!(
        "yolov9-s-fp32",
        "detect/yolov9s.onnx",
        "GPL-3.0",
        28_646_321,
        "eea64a3c3cf1f18b7e03bfb86bc7e4983300b62cbb1a7c4f9d995513dbdf02ad",
        "https://huggingface.co/mobilint/YOLOv9s/resolve/main/yolov9s.onnx"
    ),
    // Remove Background (`cutoutEmbed` / `cutoutDecode`, `crate::vision::cutout`): SAM 2.1
    // (Meta, Apache-2.0) Base+ and Tiny, exported here by `model-export/sam2/export_sam2.py`
    // (no public download): the image encoder as float16, the decoder as float32.
    depth_file!(
        "sam2.1-base-plus-encoder",
        "sam2/base_plus-encoder-fp16.onnx",
        "Apache-2.0",
        139_446_595,
        "3f810626016f202c31aac67040fb562fe60de06806b7a37c6afaaf2e05248684"
    ),
    depth_file!(
        "sam2.1-base-plus-decoder",
        "sam2/base_plus-decoder.onnx",
        "Apache-2.0",
        17_834_381,
        "0cebabb779737ecf77a21ee6a52e39f5d216b93484efa3d7da66fd11849cd6a3"
    ),
    depth_file!(
        "sam2.1-tiny-encoder",
        "sam2/tiny-encoder-fp16.onnx",
        "Apache-2.0",
        55_047_926,
        "5ab630b23c220631424d0aec9ea3a07f2159484cc148252da34dc13bd890a7b6"
    ),
    depth_file!("sam2.1-tiny-decoder", "sam2/tiny-decoder.onnx", "Apache-2.0", 17_834_355, "7df92e519e492ddcf4b0c150a802d1cf24ba4b1866652f77fa73feaa219a3082"),
    // Remove Background propagation (`cutoutPropagate`, `crate::vision::cutout_prop`): the
    // memory encoder (float32) and the memory attention (float16) of the same exports.
    depth_file!(
        "sam2.1-base-plus-memory-encoder",
        "sam2/base_plus-memory_encoder.onnx",
        "Apache-2.0",
        5_573_711,
        "53f1af2c08715facfaa9d971f2ced68312933f625535c7d1e6d62f43192bd859"
    ),
    depth_file!(
        "sam2.1-base-plus-memory-attention",
        "sam2/base_plus-memory_attention-fp16.onnx",
        "Apache-2.0",
        18_791_176,
        "d8c776c0093c6cdf02d3aefe73e26a32f101d88e9f49aab32bf7b409628900bd"
    ),
    depth_file!(
        "sam2.1-tiny-memory-encoder",
        "sam2/tiny-memory_encoder.onnx",
        "Apache-2.0",
        5_573_711,
        "bb8c55f6eed036118d901d0b21a5a819635e428a44d8e8cfe1a6042f1f078926"
    ),
    depth_file!(
        "sam2.1-tiny-memory-attention",
        "sam2/tiny-memory_attention-fp16.onnx",
        "Apache-2.0",
        18_791_167,
        "de93ff304043c3db48fb5600df46c3620f9ea52238a8058d3d037bf987771fb7"
    ),
    // The Silero VAD v5 (Silero Team, MIT), the neural voice detector of
    // `recognise` (`speech::whisper::silero`), from the project's v5.1.2 release (checked file:
    // 2 327 524 bytes).
    Builtin {
        id: crate::speech::whisper::silero::MODEL_ID,
        file: "vad/silero_vad.onnx",
        sha256: "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
        size: 2_327_524,
        licence: "MIT",
        kind: ModelKind::Onnx,
        source: Some("https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"),
        base: Base::Models,
        torch_hub: None,
    },
    // Voice Isolation Fast (`separate {model: "dfn3"}`, `crate::audio::separate`):
    // DeepFilterNet3's three graphs and its config (MIT OR Apache-2.0), installed by hand: the
    // official pack is a tarball the downloader can't unpack
    // (https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3_onnx.tar.gz,
    // 7 983 136 bytes). Sizes and SHA-256 of the unpacked files (checked 2026-10-30).
    audio_file(
        "dfn3-enc",
        "audio/dfn3/enc.onnx",
        ModelKind::Onnx,
        "MIT OR Apache-2.0",
        1_954_042,
        "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916",
    ),
    audio_file(
        "dfn3-erb-dec",
        "audio/dfn3/erb_dec.onnx",
        ModelKind::Onnx,
        "MIT OR Apache-2.0",
        3_292_397,
        "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895",
    ),
    audio_file(
        "dfn3-df-dec",
        "audio/dfn3/df_dec.onnx",
        ModelKind::Onnx,
        "MIT OR Apache-2.0",
        3_340_803,
        "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a",
    ),
    audio_file(
        "dfn3-config",
        "audio/dfn3/config.ini",
        ModelKind::Config,
        "MIT OR Apache-2.0",
        2_067,
        "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290",
    ),
    // Voice Isolation Best (`separate {model: "htdemucs"}`, `crate::audio::separate_best`):
    // the fine-tuned vocals hybrid transformer separator (checkpoint `04573f0d-f3cf25b2.th`, MIT)
    // exported here without its STFT (`..\model-export\htdemucs\export_htdemucs.py --vocals-only`,
    // opset 17, fp32; 2026-10-31). No public download: installed by hand.
    audio_file(
        crate::audio::demucs::MODEL_ID,
        crate::audio::demucs::MODEL_FILE,
        ModelKind::Onnx,
        "MIT",
        174_265_619,
        "107eeb780808f0350fbcc79184dadbcca40ccf371a6cae7ea99d6f02a5a5b411",
    ),
    // Speech enhancement (`enhance`, `crate::audio::enhance`), installed by hand
    // from the earlier spikes' exports (`..\model-export\{clearvoice,sidon}\export_*.py`, ONNX
    // opset 17, fp32; 2026-10-31): no public download. ClearVoice's MossFormer2 SE / SR 48 kHz
    // (ClearerVoice-Studio, code and checkpoints Apache-2.0). Sidon (`sarulab-speech/sidon-v0.1`,
    // encoder + vocoder): licence unverified (the cache held no model card).
    audio_file(
        crate::audio::enhance::CV_SE,
        "audio/clearvoice/mossformer2_se_48k.onnx",
        ModelKind::Onnx,
        "Apache-2.0",
        227_975_208,
        "d9c5c7b6a2389e20d63b990f5333719b4716fd7f2d32b48321691c9ffbbf1218",
    ),
    audio_file(
        crate::audio::enhance::CV_SR,
        "audio/clearvoice/mossformer2_sr_48k.onnx",
        ModelKind::Onnx,
        "Apache-2.0",
        445_487_845,
        "a04ddadb7e9a43dc2a2b2536ddaea9459cffc4128c9375b14ad4776e0121844f",
    ),
    audio_file(
        crate::audio::enhance::SIDON_FE,
        "audio/sidon/sidon_fe.onnx",
        ModelKind::Onnx,
        "unverified",
        795_637_047,
        "00811dda406657fea9f7374e171001cf06f3d99fd1ff982f2d3260a592b98e1f",
    ),
    audio_file(
        crate::audio::enhance::SIDON_DEC,
        "audio/sidon/sidon_dec.onnx",
        ModelKind::Onnx,
        "unverified",
        209_854_925,
        "9517b3ee216130824de53b63bd2a3f979311af8a2a8edb86fe34a8e2d3384d8b",
    ),
];

/// A file under the models folder with no download source (installed by hand).
const fn audio_file(id: &'static str, file: &'static str, kind: ModelKind, licence: &'static str, size: u64, sha256: &'static str) -> Builtin {
    Builtin { id, file, sha256, size, licence, kind, source: None, base: Base::Models, torch_hub: None }
}

/// Hollistic's own frame weights folder inside the models folder
/// (`<models>/frame-weights`): frame-engine weights are looked up in the configured frame
/// weights folder first, then here, and downloaded here (the configured folder may belong to
/// another program and is only read).
pub const OWN_FRAME_WEIGHTS: &str = "frame-weights";

/// Why `spec` can't be used (`None`: it can).
pub fn invalid(spec: &ModelSpec) -> Option<String> {
    let id = &spec.id;
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-')) {
        return Some(format!("model id {id:?}: use a-z, 0-9, '.', '_' or '-'"));
    }
    if relative_path(&spec.file).is_none() {
        return Some(format!("{id}: file {:?} must be a relative path inside its folder", spec.file));
    }
    if spec.sha256.len() != 64 || !spec.sha256.chars().all(|c| c.is_ascii_digit() || matches!(c, 'a'..='f')) {
        return Some(format!("{id}: sha256 must be 64 lowercase hex digits"));
    }
    if spec.size == 0 {
        return Some(format!("{id}: size must be the file's size in bytes"));
    }
    // A kind this version doesn't know (from a newer registry file).
    if spec.kind == ModelKind::Other {
        return Some(format!("{id}: unknown model kind (a newer Hollistic's registry entry?)"));
    }
    None
}

/// `file` (`/` or `\` separated) as a path that stays inside its folder: no root, drive,
/// `..`, `.` or empty parts.
pub fn relative_path(file: &str) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for part in file.split(['/', '\\']) {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') || part.ends_with(' ') || part.ends_with('.') {
            return None;
        }
        out.push(part);
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

/// The models a worker knows.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    specs: Vec<ModelSpec>,
}

impl Registry {
    /// The built-in entries.
    pub fn builtin() -> Registry {
        Registry { specs: BUILTIN.iter().map(Builtin::spec).collect() }
    }

    /// The built-in entries plus those in `extra` (a JSON array). Invalid entries are skipped
    /// and reported; an unreadable file is an error.
    pub fn load(extra: Option<&Path>) -> Result<(Registry, Vec<String>), String> {
        let mut r = Registry::builtin();
        let mut warnings = Vec::new();
        if let Some(path) = extra {
            let text = std::fs::read_to_string(path).map_err(|e| format!("model registry {}: {e}", path.display()))?;
            // Entry by entry: one entry this version can't read (a field missing,
            // a kind it doesn't know) is skipped with a warning instead of refusing the file.
            let entries: Vec<serde_json::Value> = serde_json::from_str(&text).map_err(|e| format!("model registry {}: {e}", path.display()))?;
            for (i, v) in entries.into_iter().enumerate() {
                let what = v.get("id").and_then(serde_json::Value::as_str).map_or_else(|| format!("entry {}", i + 1), str::to_string);
                match serde_json::from_value::<ModelSpec>(v) {
                    Ok(s) => {
                        if let Err(e) = r.add(s) {
                            warnings.push(e);
                        }
                    }
                    Err(e) => warnings.push(format!("{what}: {e}")),
                }
            }
        }
        Ok((r, warnings))
    }

    /// Add `spec`, replacing an entry with the same id.
    pub fn add(&mut self, spec: ModelSpec) -> Result<(), String> {
        if let Some(why) = invalid(&spec) {
            return Err(why);
        }
        match self.specs.iter_mut().find(|s| s.id == spec.id) {
            Some(s) => *s = spec,
            None => self.specs.push(spec),
        }
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&ModelSpec> {
        self.specs.iter().find(|s| s.id == id)
    }

    pub fn all(&self) -> &[ModelSpec] {
        &self.specs
    }
}

/// The folders models live in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dirs {
    pub models: Option<PathBuf>,
    pub frame_weights: Option<PathBuf>,
    /// PyTorch's hub checkpoints folder ([`torch_hub_dir`]), searched read-only.
    pub torch_hub: Option<PathBuf>,
}

impl Dirs {
    pub fn from_config(c: &Config) -> Dirs {
        Dirs { models: models_dir(c), frame_weights: c.frame_weights_dir.clone(), torch_hub: torch_hub_dir(&|k| std::env::var_os(k)) }
    }

    pub fn base(&self, base: Base) -> Option<&Path> {
        match base {
            Base::Models => self.models.as_deref(),
            Base::FrameWeights => self.frame_weights.as_deref(),
        }
    }

    /// `<models>/frame-weights`, when the models folder is set.
    pub fn own_frame_weights(&self) -> Option<PathBuf> {
        Some(self.models.as_deref()?.join(OWN_FRAME_WEIGHTS))
    }

    /// Where `spec` lives (whether or not it is there), and where `download` writes it.
    /// Frame weights go to [`Dirs::own_frame_weights`] when the models folder is
    /// set (the configured frame weights folder is only read).
    pub fn path(&self, spec: &ModelSpec) -> Result<PathBuf, String> {
        if spec.base == Base::FrameWeights
            && let Some(own) = self.own_frame_weights()
        {
            let rel = relative_path(&spec.file).ok_or_else(|| format!("{}: bad file path {:?}", spec.id, spec.file))?;
            return Ok(own.join(rel));
        }
        let dir = self.base(spec.base).ok_or_else(|| match spec.base {
            // Plain words (this reaches people); the worker takes --models-dir / EFFECTCRAFT_MODELS_DIR.
            Base::Models => "no models folder is chosen yet".to_string(),
            Base::FrameWeights => "no frame weights folder is chosen yet".to_string(),
        })?;
        let rel = relative_path(&spec.file).ok_or_else(|| format!("{}: bad file path {:?}", spec.id, spec.file))?;
        Ok(dir.join(rel))
    }

    /// `spec`'s file when it is there with the registry's size (else its copy in
    /// PyTorch's hub cache, when it has one of that size).
    pub fn locate(&self, spec: &ModelSpec) -> Option<PathBuf> {
        let sized = |p: PathBuf| std::fs::metadata(&p).ok().filter(|m| m.is_file() && m.len() == spec.size).map(|_| p);
        // Frame weights: the configured folder first, then Hollistic's own.
        if spec.base == Base::FrameWeights {
            let rel = relative_path(&spec.file)?;
            return self
                .frame_weights
                .as_deref()
                .map(|d| d.join(&rel))
                .and_then(sized)
                .or_else(|| self.own_frame_weights().map(|d| d.join(&rel)).and_then(sized));
        }
        self.path(spec).ok().and_then(sized).or_else(|| self.torch_hub_path(spec).and_then(sized))
    }

    /// Where `spec`'s copy in PyTorch's hub cache would be.
    pub fn torch_hub_path(&self, spec: &ModelSpec) -> Option<PathBuf> {
        Some(self.torch_hub.as_deref()?.join(relative_path(spec.torch_hub.as_deref()?)?))
    }
}

/// PyTorch's hub checkpoints folder (in the protocol crate, which the app reads too).
pub use effectcraft_ml_protocol::torch_hub_dir;

/// The models folder: `--models-dir`, else `EFFECTCRAFT_MODELS_DIR` (both read into `c`).
pub fn models_dir(c: &Config) -> Option<PathBuf> {
    c.models_dir.clone()
}

/// The URL `download` fetches `spec` from (`None`: not downloadable with this mirror).
pub fn source_url(spec: &ModelSpec, mirror: Option<&str>) -> Option<String> {
    let src = spec.source.as_deref()?.trim();
    if src.starts_with("http://") || src.starts_with("https://") {
        return Some(src.to_string());
    }
    let mirror = mirror?.trim();
    if !(mirror.starts_with("http://") || mirror.starts_with("https://")) || src.is_empty() {
        return None;
    }
    Some(format!("{}/{}", mirror.trim_end_matches('/'), src.trim_start_matches('/')))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn spec(id: &str) -> ModelSpec {
        ModelSpec {
            id: id.into(),
            file: format!("sub/{id}.onnx"),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
            size: 3,
            licence: "MIT".into(),
            kind: ModelKind::Onnx,
            source: Some(format!("w/{id}.onnx")),
            base: Base::Models,
            torch_hub: None,
        }
    }

    /// The Silero VAD is a built-in entry with the size and SHA-256 of the checked
    /// v5.1.2 file (a download is verified against them).
    #[test]
    fn the_silero_vad_is_pinned() {
        let r = Registry::builtin();
        let s = r.get(crate::speech::whisper::silero::MODEL_ID).expect("built in");
        assert_eq!(invalid(s), None);
        assert_eq!((s.size, s.sha256.as_str()), (2_327_524, "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"));
        assert!(s.source.as_deref().is_some_and(|u| u.contains("/v5.1.2/")), "the release the hash is of");
    }

    /// DeepFilterNet3's four files are built-in entries under `audio/dfn3/` with the
    /// sizes and SHA-256 checked on disk, installed by hand (no source), and their ids are the
    /// ones `separate` loads.
    #[test]
    fn the_dfn3_rows_are_pinned() {
        let r = Registry::builtin();
        let want = [
            ("dfn3-enc", "enc.onnx", ModelKind::Onnx, 1_954_042, "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916"),
            ("dfn3-erb-dec", "erb_dec.onnx", ModelKind::Onnx, 3_292_397, "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895"),
            ("dfn3-df-dec", "df_dec.onnx", ModelKind::Onnx, 3_340_803, "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a"),
            ("dfn3-config", "config.ini", ModelKind::Config, 2_067, "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290"),
        ];
        for (id, file, kind, size, sha) in want {
            let s = r.get(id).unwrap_or_else(|| panic!("{id} is built in"));
            assert_eq!(invalid(s), None);
            assert_eq!((s.file.as_str(), s.kind, s.size, s.sha256.as_str()), (format!("audio/dfn3/{file}").as_str(), kind, size, sha), "{id}");
            assert_eq!((s.source.as_deref(), s.base, s.licence.as_str()), (None, Base::Models, "MIT OR Apache-2.0"), "{id}");
        }
        for id in crate::audio::separate::MODEL_IDS {
            assert!(want.iter().any(|w| w.0 == id), "{id}: separate loads a model without a row");
        }
        // The separation export: our own file, installed by hand where Best's hint says.
        let s = r.get(crate::audio::demucs::MODEL_ID).expect("built in");
        assert_eq!(invalid(s), None);
        assert_eq!((s.file.as_str(), s.source.as_deref(), s.kind, s.licence.as_str()), (crate::audio::demucs::MODEL_FILE, None, ModelKind::Onnx, "MIT"));
    }

    /// With the files missing, the worker's `check` reports the Voice Isolation
    /// models as manual (installed by hand: nothing to download) and not present.
    #[test]
    fn missing_voice_isolation_files_check_as_manual() {
        use effectcraft_ml_protocol::{CheckParams, CheckReply, Command, Event};
        let dir = crate::testutil::temp("dfn3-check");
        let config = crate::config::Config { models_dir: Some(dir.clone()), ..crate::config::Config::default() };
        let specs: Vec<ModelSpec> = BUILTIN.iter().filter(|b| b.id.starts_with("dfn3-") || b.id == crate::audio::demucs::MODEL_ID).map(Builtin::spec).collect();
        assert_eq!(specs.len(), 5);
        let (e, buf) = crate::testutil::engine(config, specs);
        let j = e.register(1).unwrap();
        e.run(&j, Command::Check(CheckParams { models: None, verify: false }));
        let Some(Event::Done(d)) = buf.events().pop() else { panic!("{:?}", buf.events()) };
        let r: CheckReply = d.decode().unwrap();
        assert_eq!(r.models.len(), 5);
        for m in &r.models {
            assert!(m.manual && !m.present && !m.downloadable, "{m:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The restoration and upscaling picks: one row per installed export, manual
    /// (no source), under the frame weights folder at `<method>/<id>.onnx`, every offered model
    /// with at least one; the retired ones have none.
    #[test]
    fn the_restore_and_upscale_rows_are_pinned() {
        use effectcraft_ml_protocol::{OFFERED_RESTORE_MODELS, OFFERED_UPSCALE_MODELS, RETIRED_RESTORE_MODELS, RETIRED_UPSCALE_MODELS};
        let reg = Registry::builtin();
        let rows: Vec<&ModelSpec> = reg
            .all()
            .iter()
            .filter(|s| OFFERED_RESTORE_MODELS.iter().chain(OFFERED_UPSCALE_MODELS).any(|m| s.id == format!("{m}-fp16") || s.id == format!("{m}-fp32")))
            .collect();
        let ids: Vec<&str> = rows.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "compact-fp16",
                "scunet-fp32",
                "deh264_real-fp16",
                "deh264_span-fp16",
                "dehalo-fp16",
                "hurrdeblur-fp16",
                "restormer_defocus-fp16",
                "restormer_defocus-fp32",
                "public_realplksr-fp32",
                "bhi_realplksr-fp16",
                "bhi_realplksr-fp32",
                "animesharp4-fp16",
                "anisd_realplksr-fp16",
                "anisd_realplksr-fp32",
                "vhs2hd-fp16",
                "vhs2hd-fp32",
                "liveaction_span-fp32",
                "anisd_span-fp32",
                "realviformer-fp32",
            ]
        );
        for s in rows.iter().filter(|s| s.id != "compact-fp16") {
            let method = s.id.rsplit_once('-').map_or("", |(m, _)| m);
            // 2xPublic's Split / Concat re-export has its own file name.
            let file = if s.id == "public_realplksr-fp32" { format!("{method}/{method}-fp32sc.onnx") } else { format!("{method}/{}.onnx", s.id) };
            assert_eq!(s.file, file, "{}", s.id);
            assert_eq!((s.source.as_deref(), s.base, s.kind), (None, Base::FrameWeights, ModelKind::Onnx), "{}", s.id);
            // HurrDeblur is the one row under 0.9 MB (pinned exactly below); the bar
            // still catches a digit dropped from any other row's size.
            let floor = if s.id == "hurrdeblur-fp16" { 90_000 } else { 900_000 };
            assert!(s.size > floor && s.sha256.len() == 64, "{}", s.id);
        }
        assert_eq!(
            reg.get("scunet-fp32").map(|s| (s.size, s.sha256.as_str())),
            Some((73_930_995, "46bb093a8a9f9c2f21e1f54e736b8907c4e7af637c1e20064a5641ada1942fbb"))
        );
        assert_eq!(reg.get("bhi_realplksr-fp16").map(|s| s.size), Some(15_189_526));
        // HurrDeblur (the user OK'd the download): offered, a manual row.
        assert_eq!(
            reg.get("hurrdeblur-fp16").map(|s| (s.file.as_str(), s.size, s.sha256.as_str(), s.licence.as_str())),
            Some(("hurrdeblur/hurrdeblur-fp16.onnx", 93_366, "fd23ab8fb6caca51bcef545eba13baec683827b6b62b0667d69a693ddef63659", "WTFPL"))
        );
        // The Split / Concat float32 re-export, not the earlier file older builds pin.
        assert_eq!(
            reg.get("public_realplksr-fp32").map(|s| (s.file.as_str(), s.size, s.sha256.as_str(), s.licence.as_str())),
            Some((
                "public_realplksr/public_realplksr-fp32sc.onnx",
                29_667_772,
                "dc88f0d4d81034e8ff35dba72cb48b1ace8647021e86ecbf39f26dc0fe4ac9dc",
                "Apache-2.0"
            ))
        );
        assert!(reg.get("public_realplksr-fp16").is_none(), "float32 only (2476: no float16 split within 0.01)");
        for m in RETIRED_RESTORE_MODELS.iter().chain(RETIRED_UPSCALE_MODELS) {
            assert!(reg.get(&format!("{m}-fp16")).is_none() && reg.get(&format!("{m}-fp32")).is_none(), "{m}");
        }
        // RealViformer's step export is registered (float32 only); its PyTorch weights file
        // beside it is not a registry file.
        assert_eq!(
            reg.get("realviformer-fp32").map(|s| (s.file.as_str(), s.size, s.licence.as_str())),
            Some(("realviformer/realviformer-fp32.onnx", 23_955_921, "MIT"))
        );
        assert!(reg.get("realviformer-fp16").is_none());
        assert!(reg.all().iter().all(|s| !s.file.contains("realviformer_weights")), "the .pth is not a model file");
    }

    #[test]
    fn builtin_entries_are_valid_and_unique() {
        let r = Registry::builtin();
        for (i, s) in r.all().iter().enumerate() {
            assert_eq!(invalid(s), None);
            assert!(r.all().iter().skip(i + 1).all(|o| o.id != s.id), "{} twice", s.id);
        }
    }

    #[test]
    fn paths_stay_inside_their_folder() {
        assert_eq!(relative_path("a/b.onnx"), Some(PathBuf::from("a").join("b.onnx")));
        assert_eq!(relative_path("a\\b.onnx"), Some(PathBuf::from("a").join("b.onnx")));
        for bad in ["", "/a", "../a", "a/../b", "C:/a", "C:a", "a//b", "a/./b", "a/b.", "a/b ", "\\\\server\\share"] {
            assert_eq!(relative_path(bad), None, "{bad}");
        }
    }

    #[test]
    fn invalid_entries_are_refused() {
        let mut r = Registry::default();
        assert!(r.add(ModelSpec { id: "Bad Id".into(), ..spec("x") }).is_err());
        assert!(r.add(ModelSpec { file: "../x".into(), ..spec("x") }).is_err());
        assert!(r.add(ModelSpec { sha256: "ABC".into(), ..spec("x") }).is_err());
        assert!(r.add(ModelSpec { size: 0, ..spec("x") }).is_err());
        r.add(spec("x")).unwrap();
        r.add(ModelSpec { size: 9, ..spec("x") }).unwrap();
        assert_eq!(r.all().len(), 1);
        assert_eq!(r.get("x").map(|s| s.size), Some(9));
    }

    #[test]
    fn extra_registry_files_load_with_warnings() {
        let dir = std::env::temp_dir().join(format!("ec-ml-reg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("r.json");
        let good = serde_json::to_value(spec("good")).unwrap();
        std::fs::write(&file, serde_json::json!([good, {"id": "bad", "file": "/abs", "sha256": "", "size": 1, "licence": "", "kind": "onnx"}]).to_string())
            .unwrap();
        let (r, warnings) = Registry::load(Some(&file)).unwrap();
        assert!(r.get("good").is_some());
        assert!(r.get("bad").is_none());
        assert_eq!(warnings.len(), 1);
        // An entry of an unknown kind or with a field missing is skipped, the rest load.
        let other = serde_json::to_value(spec("other")).unwrap();
        let mut future = serde_json::to_value(spec("future")).unwrap();
        future["kind"] = "gguf".into();
        std::fs::write(&file, serde_json::json!([good, {"id": "nofile", "kind": "onnx"}, future, other]).to_string()).unwrap();
        let (r, warnings) = Registry::load(Some(&file)).unwrap();
        assert!(r.get("good").is_some() && r.get("other").is_some(), "{warnings:?}");
        assert!(r.get("future").is_none() && r.get("nofile").is_none());
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings.iter().any(|w| w.starts_with("nofile:")) && warnings.iter().any(|w| w.contains("unknown model kind")), "{warnings:?}");
        std::fs::write(&file, "not json").unwrap();
        assert!(Registry::load(Some(&file)).is_err());
        assert!(Registry::load(Some(&dir.join("missing.json"))).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn locate_needs_the_right_size_in_the_right_folder() {
        let dir = std::env::temp_dir().join(format!("ec-ml-loc-{}", std::process::id()));
        let s = spec("m");
        let dirs = Dirs { models: Some(dir.clone()), frame_weights: None, torch_hub: None };
        assert_eq!(dirs.locate(&s), None);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub").join("m.onnx"), b"ab").unwrap();
        assert_eq!(dirs.locate(&s), None);
        std::fs::write(dir.join("sub").join("m.onnx"), b"abc").unwrap();
        assert_eq!(dirs.locate(&s), Some(dir.join("sub").join("m.onnx")));
        let fw = ModelSpec { base: Base::FrameWeights, ..s };
        let no_models = Dirs { models: None, ..dirs.clone() };
        assert!(no_models.path(&fw).unwrap_err().contains("frame weights"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Frame weights are read from the configured folder first, then from
    /// `<models>/frame-weights`, and downloaded into the latter (the configured folder is only read).
    #[test]
    fn frame_weights_are_read_from_both_folders_and_written_to_our_own() {
        let dir = std::env::temp_dir().join(format!("ec-ml-fw-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (theirs, models) = (dir.join("theirs"), dir.join("models"));
        let s = ModelSpec { base: Base::FrameWeights, ..spec("m") };
        let dirs = Dirs { models: Some(models.clone()), frame_weights: Some(theirs.clone()), torch_hub: None };
        let ours = models.join(OWN_FRAME_WEIGHTS).join("sub").join("m.onnx");
        assert_eq!(dirs.path(&s).unwrap(), ours);
        assert_eq!(dirs.locate(&s), None);
        std::fs::create_dir_all(ours.parent().unwrap()).unwrap();
        std::fs::write(&ours, b"abc").unwrap();
        assert_eq!(dirs.locate(&s), Some(ours.clone()));
        std::fs::create_dir_all(theirs.join("sub")).unwrap();
        std::fs::write(theirs.join("sub").join("m.onnx"), b"xyz").unwrap();
        assert_eq!(dirs.locate(&s), Some(theirs.join("sub").join("m.onnx")), "the configured folder wins");
        let only_theirs = Dirs { models: None, ..dirs.clone() };
        assert_eq!(only_theirs.path(&s).unwrap(), theirs.join("sub").join("m.onnx"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sources_resolve_against_the_mirror() {
        let s = spec("m");
        assert_eq!(source_url(&s, None), None);
        assert_eq!(source_url(&s, Some("https://example.invalid/weights/")).as_deref(), Some("https://example.invalid/weights/w/m.onnx"));
        assert_eq!(source_url(&s, Some("file:///c:/x")), None);
        let full = ModelSpec { source: Some("https://example.invalid/x.bin".into()), ..spec("m") };
        assert_eq!(source_url(&full, None).as_deref(), Some("https://example.invalid/x.bin"));
        assert_eq!(source_url(&ModelSpec { source: None, ..spec("m") }, Some("https://example.invalid")), None);
    }

    /// A model missing from the models folder is found read-only in PyTorch's hub
    /// cache (by size); the models folder wins when both have it.
    #[test]
    fn torch_hub_copies_are_found_in_place() {
        let dir = std::env::temp_dir().join(format!("ec-ml-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hub = dir.join("torch").join("hub").join("checkpoints");
        std::fs::create_dir_all(&hub).unwrap();
        let s = ModelSpec { torch_hub: Some("model.pt".into()), ..spec("m") };
        let dirs = Dirs { models: Some(dir.join("models")), frame_weights: None, torch_hub: Some(hub.clone()) };
        assert_eq!(dirs.locate(&s), None);
        std::fs::write(hub.join("model.pt"), b"abcd").unwrap();
        assert_eq!(dirs.locate(&s), None, "wrong size");
        std::fs::write(hub.join("model.pt"), b"abc").unwrap();
        assert_eq!(dirs.locate(&s), Some(hub.join("model.pt")));
        assert_eq!(dirs.locate(&spec("m")), None, "only entries that name a hub file");
        std::fs::create_dir_all(dir.join("models").join("sub")).unwrap();
        std::fs::write(dir.join("models").join("sub").join("m.onnx"), b"xyz").unwrap();
        assert_eq!(dirs.locate(&s), Some(dir.join("models").join("sub").join("m.onnx")));
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| std::ffi::OsString::from(v));
        assert_eq!(torch_hub_dir(&env(&[("TORCH_HOME", "/t"), ("USERPROFILE", "/u")])), Some(PathBuf::from("/t").join("hub").join("checkpoints")));
        assert_eq!(torch_hub_dir(&env(&[("XDG_CACHE_HOME", "/c")])), Some(PathBuf::from("/c").join("torch").join("hub").join("checkpoints")));
        assert_eq!(torch_hub_dir(&env(&[("USERPROFILE", "/u")])), Some(PathBuf::from("/u").join(".cache").join("torch").join("hub").join("checkpoints")));
        assert_eq!(torch_hub_dir(&env(&[])), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The component catalog (`effectcraft-components`) pins the worker's files again: every
    /// one of them must be a registry entry with the same file, folder, size and SHA-256, and a
    /// download source that agrees (a URL the same, a mirror path the same, an archive member or a
    /// hand-installed file none).
    #[test]
    fn the_component_catalog_agrees_with_the_registry() {
        use effectcraft_components::catalog::{self as cat, Item, Registry as R, Source};
        let reg = Registry::builtin();
        let mut checked = 0;
        for c in cat::CATALOG {
            for item in c.items.iter().chain(c.small_card_items.unwrap_or(&[])) {
                let (files, source): (Vec<cat::FileSpec>, Option<Source>) = match item {
                    Item::File { file, source } => (vec![*file], Some(*source)),
                    Item::Archive(a) => (a.members.iter().map(|m| m.file).collect(), None),
                };
                for f in files.into_iter().filter(|f| f.registry == R::Worker) {
                    let s = reg.get(f.id).unwrap_or_else(|| panic!("{}: {} is not in the worker registry", c.id, f.id));
                    assert_eq!((s.file.as_str(), s.size, Some(s.sha256.as_str())), (f.path, f.size, f.sha256), "{}", f.id);
                    let base = if f.base == cat::Base::FrameWeights { Base::FrameWeights } else { Base::Models };
                    assert_eq!(s.base, base, "{}", f.id);
                    match source {
                        Some(Source::Url(u)) | Some(Source::Mirror(u)) => assert_eq!(s.source.as_deref(), Some(u), "{}", f.id),
                        Some(Source::Manual) | None => assert_eq!(s.source, None, "{}", f.id),
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked >= 20, "{checked}");
    }
}
