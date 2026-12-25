//! The optional parts Hollistic can download, as people see them: one [`Component`] per thing a
//! feature needs ("Auto captions", "AI libraries"), each with its files.
//!
//! The file pins (path, size, SHA-256, source) repeat the three registries the app loads from:
//! the ML worker's (`effectcraft-ml`'s `models::BUILTIN`, [`Registry::Worker`]), Roto Brush /
//! Face Tracking's (`effectcraft-segment`'s `MODELS`, [`Registry::Segment`]) and Dub to English's
//! voice package (FilmCraft's Kokoro catalog, [`Registry::Kokoro`]). Tests in `effectcraft-ml`
//! and `effectcraft-engine` fail when a pin here and the registry's disagree. The runtime
//! libraries ([`Registry::Runtime`]) are the DLLs the app looks for in `ort\` and `cuda\bin\`,
//! taken from the PyPI wheels `effectcraft-aibridge`'s `setup::PINS` names.

use serde::Serialize;

/// How soon someone needs a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Tier {
    /// Every AI feature needs it (plain editing needs nothing).
    RequiredForAi,
    /// Worth getting now: the popular feature, or small parts that make kept features work.
    Recommended,
    /// Large or niche: get it when you first use the feature.
    Later,
}

/// The folder a file lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Base {
    /// The models folder.
    Models,
    /// `<models>\frame-weights` (also searched: a configured frame weights folder).
    FrameWeights,
    /// The Roto Brush / Face Tracking models folder (`<models>\roto`).
    Roto,
    /// The runtime's `ort` folder.
    RuntimeOrt,
    /// The runtime's `cuda\bin` folder.
    RuntimeCuda,
}

/// Which of the app's lists a file belongs to (for the consistency tests and for agents).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Registry {
    Worker,
    Segment,
    Kokoro,
    Runtime,
}

/// One file on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileSpec {
    /// The registry id (the DLL's name for runtime files).
    pub id: &'static str,
    pub registry: Registry,
    /// Relative to its [`Base`], `/`-separated.
    pub path: &'static str,
    pub base: Base,
    pub size: u64,
    /// Lowercase hex. `None` only for files taken out of an archive whose SHA-256 is checked
    /// (the zip's CRC-32 then checks each file).
    pub sha256: Option<&'static str>,
}

/// Where a single file is downloaded from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A public `https://` URL.
    Url(&'static str),
    /// A path under the distributor's weights mirror (`weightsMirror`).
    Mirror(&'static str),
    /// No download: only a copy shipped beside the app (or installed by hand) can provide it.
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ArchiveFormat {
    Zip,
    TarGz,
}

/// A file inside an archive and where it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    /// The end of the entry's path inside the archive (`bin/cublas64_13.dll`): an entry matches
    /// when it is this or ends with `/` + this.
    pub suffix: &'static str,
    pub file: FileSpec,
}

/// A downloaded archive that a few files are taken out of (it is deleted afterwards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveSpec {
    /// The download's file name.
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub format: ArchiveFormat,
    pub members: &'static [Member],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    File { file: FileSpec, source: Source },
    Archive(ArchiveSpec),
}

impl Item {
    /// The files this item leaves on disk.
    pub fn files(&self) -> Vec<FileSpec> {
        match self {
            Item::File { file, .. } => vec![*file],
            Item::Archive(a) => a.members.iter().map(|m| m.file).collect(),
        }
    }

    /// Bytes downloaded to get it from nothing.
    pub fn download_bytes(&self) -> u64 {
        match self {
            Item::File { file, .. } => file.size,
            Item::Archive(a) => a.size,
        }
    }
}

/// One thing people can get.
#[derive(Clone, Copy, Debug)]
pub struct Component {
    /// Stable id (`captions`, `runtime`).
    pub id: &'static str,
    /// Plain name.
    pub name: &'static str,
    /// One short sentence: what it's for.
    pub what_for: &'static str,
    /// The features that need it, by their names in the app.
    pub features: &'static [&'static str],
    /// The engine commands that need it.
    pub commands: &'static [&'static str],
    pub tier: Tier,
    /// When the licence limits use: in plain words.
    pub licence: Option<&'static str>,
    /// Other components it can't work without.
    pub needs: &'static [&'static str],
    /// It runs on the AI libraries, which need an NVIDIA graphics card.
    pub needs_nvidia: bool,
    pub items: &'static [Item],
    /// The variant for a graphics card under 8 GB of video memory, when it differs.
    pub small_card_items: Option<&'static [Item]>,
}

impl Component {
    /// Every file of every variant (what Remove looks at).
    pub fn all_files(&self) -> Vec<FileSpec> {
        let mut v: Vec<FileSpec> = self.items.iter().flat_map(Item::files).collect();
        for f in self.small_card_items.unwrap_or(&[]).iter().flat_map(Item::files) {
            if !v.contains(&f) {
                v.push(f);
            }
        }
        v
    }
}

/// Video memory under this picks a component's small-card variant (as Translate does).
pub const SMALL_CARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

pub const NON_COMMERCIAL: &str = "Free for personal, non-commercial use only.";

// ---------------------------------------------------------------------------------------------
// files
// ---------------------------------------------------------------------------------------------

macro_rules! whisper {
    ($id:literal, $name:literal, $file:literal, $size:expr, $sha:literal) => {
        Item::File {
            file: FileSpec {
                id: $id,
                registry: Registry::Worker,
                path: concat!("whisper/", $name, "/", $file),
                base: Base::Models,
                size: $size,
                sha256: Some($sha),
            },
            source: Source::Url(concat!("https://huggingface.co/openai/whisper-", $name, "/resolve/main/", $file)),
        }
    };
}

macro_rules! worker_file {
    ($id:literal, $path:expr, $base:ident, $size:expr, $sha:literal, $source:expr) => {
        Item::File { file: FileSpec { id: $id, registry: Registry::Worker, path: $path, base: Base::$base, size: $size, sha256: Some($sha) }, source: $source }
    };
}

macro_rules! kokoro {
    ($name:literal, $url:expr, $sha:literal, $size:expr) => {
        Item::File {
            file: FileSpec { id: $name, registry: Registry::Kokoro, path: concat!("kokoro-82m/", $name), base: Base::Models, size: $size, sha256: Some($sha) },
            source: Source::Url($url),
        }
    };
}

macro_rules! hf_kokoro {
    ($path:literal) => {
        concat!("https://huggingface.co/hexgrad/Kokoro-82M/resolve/f3ff3571791e39611d31c381e3a41a3af07b4987/", $path)
    };
}

macro_rules! dll {
    ($suffix_dir:literal, $name:literal, $base:ident, $size:expr) => {
        Member {
            suffix: concat!($suffix_dir, $name),
            file: FileSpec { id: $name, registry: Registry::Runtime, path: $name, base: Base::$base, size: $size, sha256: None },
        }
    };
}

const SILERO: Item = worker_file!(
    "silero-vad",
    "vad/silero_vad.onnx",
    Models,
    2_327_524,
    "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
    Source::Url("https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx")
);

const CAPTIONS: &[Item] = &[
    whisper!(
        "whisper-large-v3-turbo",
        "large-v3-turbo",
        "model.safetensors",
        1_617_824_864,
        "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"
    ),
    whisper!(
        "whisper-large-v3-turbo-tokenizer",
        "large-v3-turbo",
        "tokenizer.json",
        2_710_337,
        "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"
    ),
    SILERO,
];

const CAPTIONS_SMALL: &[Item] = &[
    whisper!("whisper-small", "small", "model.safetensors", 966_995_080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
    whisper!("whisper-small-tokenizer", "small", "tokenizer.json", 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    SILERO,
];

const TRANSLATE_LARGE: &[Item] = &[
    whisper!("whisper-large-v3", "large-v3", "model.safetensors", 3_087_130_976, "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"),
    whisper!("whisper-large-v3-tokenizer", "large-v3", "tokenizer.json", 2_480_617, "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
];

const TRANSLATE_MEDIUM: &[Item] = &[
    whisper!("whisper-medium", "medium", "model.safetensors", 3_055_544_304, "62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28"),
    whisper!("whisper-medium-tokenizer", "medium", "tokenizer.json", 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
];

const WORD_TIMING: &[Item] = &[worker_file!(
    "mms-fa",
    "mms/model.pt",
    Models,
    1_262_047_414,
    "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680",
    Source::Url("https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt")
)];

const SPEAKERS: &[Item] = &[worker_file!(
    "ecapa-voxceleb",
    "quality_gate/ecapa/embedding_model.ckpt",
    Models,
    83_316_686,
    "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
    Source::Url("https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt")
)];

const DUB_VOICE: &[Item] = &[
    kokoro!("config.json", hf_kokoro!("config.json"), "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f", 2351),
    kokoro!("kokoro-v1_0.pth", hf_kokoro!("kokoro-v1_0.pth"), "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4", 327_212_226),
    kokoro!(
        "cmudict.dict",
        "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
        3_618_488
    ),
    kokoro!("af_heart.pt", hf_kokoro!("voices/af_heart.pt"), "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff", 523_425),
    kokoro!("af_bella.pt", hf_kokoro!("voices/af_bella.pt"), "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6", 523_425),
    kokoro!("af_nicole.pt", hf_kokoro!("voices/af_nicole.pt"), "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da", 523_430),
    kokoro!("af_aoede.pt", hf_kokoro!("voices/af_aoede.pt"), "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4", 523_425),
    kokoro!("af_kore.pt", hf_kokoro!("voices/af_kore.pt"), "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d", 523_420),
    kokoro!("af_sarah.pt", hf_kokoro!("voices/af_sarah.pt"), "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9", 523_425),
    kokoro!("am_michael.pt", hf_kokoro!("voices/am_michael.pt"), "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37", 523_435),
    kokoro!("am_fenrir.pt", hf_kokoro!("voices/am_fenrir.pt"), "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a", 523_430),
    kokoro!("am_puck.pt", hf_kokoro!("voices/am_puck.pt"), "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223", 523_420),
];

/// DeepFilterNet3 (MIT OR Apache-2.0): the official ONNX pack, pinned to the last commit that
/// changed it; its four files are byte-identical to the worker registry's pins (checked
/// 2026-11-13).
const VOICE_ISOLATION: &[Item] = &[Item::Archive(ArchiveSpec {
    name: "DeepFilterNet3_onnx.tar.gz",
    url: "https://github.com/Rikorose/DeepFilterNet/raw/84d57ec2c08fe08e68a13fb32a58cd7092060a0f/models/DeepFilterNet3_onnx.tar.gz",
    size: 7_983_136,
    sha256: "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616",
    format: ArchiveFormat::TarGz,
    members: &[
        Member {
            suffix: "enc.onnx",
            file: FileSpec {
                id: "dfn3-enc",
                registry: Registry::Worker,
                path: "audio/dfn3/enc.onnx",
                base: Base::Models,
                size: 1_954_042,
                sha256: Some("7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916"),
            },
        },
        Member {
            suffix: "erb_dec.onnx",
            file: FileSpec {
                id: "dfn3-erb-dec",
                registry: Registry::Worker,
                path: "audio/dfn3/erb_dec.onnx",
                base: Base::Models,
                size: 3_292_397,
                sha256: Some("ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895"),
            },
        },
        Member {
            suffix: "df_dec.onnx",
            file: FileSpec {
                id: "dfn3-df-dec",
                registry: Registry::Worker,
                path: "audio/dfn3/df_dec.onnx",
                base: Base::Models,
                size: 3_340_803,
                sha256: Some("23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a"),
            },
        },
        Member {
            suffix: "config.ini",
            file: FileSpec {
                id: "dfn3-config",
                registry: Registry::Worker,
                path: "audio/dfn3/config.ini",
                base: Base::Models,
                size: 2_067,
                sha256: Some("415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290"),
            },
        },
    ],
})];

const VOICE_ISOLATION_BEST: &[Item] = &[worker_file!(
    "htdemucs-vocals",
    "audio/htdemucs/htdemucs_vocals.onnx",
    Models,
    174_265_619,
    "107eeb780808f0350fbcc79184dadbcca40ccf371a6cae7ea99d6f02a5a5b411",
    Source::Manual
)];

const INTERPOLATION: &[Item] = &[worker_file!(
    "rife4.25-fp16",
    "rife4.25/rife4.25-fp16.onnx",
    FrameWeights,
    12_478_181,
    "d92ea2b7ff30ee1c45733431e8c593874dd82fea49619eae8ed755a4828b0716",
    Source::Mirror("rife4.25/rife4.25-fp16.onnx")
)];

/// The file of the same name in the VSGAN-tensorrt-docker "models" release is byte-identical to
/// the registry's pin (checked 2026-11-13).
const UPSCALE: &[Item] = &[worker_file!(
    "compact-fp16",
    "compact-onnx/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx",
    FrameWeights,
    1_211_575,
    "f4c39b6a5fbf4f576bc26c36df792344814b937052fb35a045b45ca67f6237b2",
    Source::Url(
        "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx"
    )
)];

const SCENE_CUTS: &[Item] = &[worker_file!(
    "maxxvit-fp16",
    "maxxvit/sc_maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx",
    FrameWeights,
    231_766_133,
    "f2e5d59d8b0376787b862f1b8e4c01d7dd27a82cd18e4db13f37d6a1fcf1dda7",
    Source::Url(
        "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/sc_maxxvitv2_rmlp_base_rw_224.sw_in12k_b80_224px_20k_coloraug0.4_6ch_clamp_softmax_fp16_op17_onnxslim.onnx"
    )
)];

const MATTE: &[Item] = &[worker_file!(
    "isnet-anime-fp32",
    "segment/isnetis.onnx",
    FrameWeights,
    176_069_933,
    "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99",
    Source::Url("https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx")
)];

const OBJECTS: &[Item] = &[worker_file!(
    "yolov9-s-fp32",
    "detect/yolov9s.onnx",
    FrameWeights,
    28_646_321,
    "eea64a3c3cf1f18b7e03bfb86bc7e4983300b62cbb1a7c4f9d995513dbdf02ad",
    Source::Url("https://huggingface.co/mobilint/YOLOv9s/resolve/main/yolov9s.onnx")
)];

const CUTOUT: &[Item] = &[
    worker_file!(
        "sam2.1-tiny-encoder",
        "sam2/tiny-encoder-fp16.onnx",
        FrameWeights,
        55_047_926,
        "5ab630b23c220631424d0aec9ea3a07f2159484cc148252da34dc13bd890a7b6",
        Source::Manual
    ),
    worker_file!(
        "sam2.1-tiny-decoder",
        "sam2/tiny-decoder.onnx",
        FrameWeights,
        17_834_355,
        "7df92e519e492ddcf4b0c150a802d1cf24ba4b1866652f77fa73feaa219a3082",
        Source::Manual
    ),
    worker_file!(
        "sam2.1-tiny-memory-encoder",
        "sam2/tiny-memory_encoder.onnx",
        FrameWeights,
        5_573_711,
        "bb8c55f6eed036118d901d0b21a5a819635e428a44d8e8cfe1a6042f1f078926",
        Source::Manual
    ),
    worker_file!(
        "sam2.1-tiny-memory-attention",
        "sam2/tiny-memory_attention-fp16.onnx",
        FrameWeights,
        18_791_167,
        "de93ff304043c3db48fb5600df46c3620f9ea52238a8058d3d037bf987771fb7",
        Source::Manual
    ),
];

const FACES: &[Item] = &[
    Item::File {
        file: FileSpec {
            id: "mediapipe-face",
            registry: Registry::Segment,
            path: "face_landmarker.task",
            base: Base::Roto,
            size: 3_758_596,
            sha256: Some("64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
        },
        source: Source::Url("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    },
    // YuNet (OpenCV Zoo, MIT, Shiqi Yu): finds the faces Blur Faces and Auto Reframe use,
    // beside the bundle (`effectcraft-segment`'s `yunet`), pinned to opencv_zoo f12e127.
    Item::File {
        file: FileSpec {
            id: "yunet-face",
            registry: Registry::Segment,
            path: "face_detection_yunet_2023mar.onnx",
            base: Base::Roto,
            size: 232_589,
            sha256: Some("8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
        },
        source: Source::Url(
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ),
    },
];

const ROTO: &[Item] = &[Item::File {
    file: FileSpec {
        id: "mobilesam",
        registry: Registry::Segment,
        path: "mobile_sam.pt",
        base: Base::Roto,
        size: 40_728_226,
        sha256: Some("6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
    },
    source: Source::Url("https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"),
}];

const PYPI: &str = "https://files.pythonhosted.org/packages/";

/// The PyPI wheels of `effectcraft-aibridge`'s `setup::PINS` (Windows x64; onnxruntime-gpu's
/// cp311 build, as `regress runtime --sync` picks). Sizes and SHA-256 from PyPI's JSON; the DLL
/// sizes from each wheel's zip directory (2026-11-13). 23 DLLs, 1 896 689 808 bytes.
const RUNTIME: &[Item] = &[
    Item::Archive(ArchiveSpec {
        name: "nvidia_cublas-13.4.0.1-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "d6/97/a7ac03495c1ca3c250f12f094dec46e945e38c06f24f3b11c168894a37d1/nvidia_cublas-13.4.0.1-py3-none-win_amd64.whl"
        ),
        size: 388_919_782,
        sha256: "37a142e2643c928f498f12f4f61c2ecd1c6c6c9608e16f6a4d45ec8d5d057733",
        format: ArchiveFormat::Zip,
        members: &[
            dll!("nvidia/cu13/bin/x86_64/", "cublas64_13.dll", RuntimeCuda, 51_572_848),
            dll!("nvidia/cu13/bin/x86_64/", "cublasLt64_13.dll", RuntimeCuda, 455_684_208),
            dll!("nvidia/cu13/bin/x86_64/", "nvblas64_13.dll", RuntimeCuda, 220_784),
        ],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_cuda_nvrtc-13.2.86-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "dd/4e/2a19f2aa79ffc822c0d2be7c161fcac5a8b43aebd554c79ff982bb44071e/nvidia_cuda_nvrtc-13.2.86-py3-none-win_amd64.whl"
        ),
        size: 40_818_138,
        sha256: "bf070582c2d8b03f681cea8d34a9de900d808607deb813a826ecb3a585606f9a",
        format: ArchiveFormat::Zip,
        members: &[
            dll!("nvidia/cu13/bin/x86_64/", "nvrtc-builtins64_132.dll", RuntimeCuda, 4_535_408),
            dll!("nvidia/cu13/bin/x86_64/", "nvrtc64_130_0.dll", RuntimeCuda, 94_862_448),
        ],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_cuda_runtime-13.2.86-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "1f/7f/0849696e8ea074fd6c30864a235ab232683c71cb8e6a88186d48fc62120f/nvidia_cuda_runtime-13.2.86-py3-none-win_amd64.whl"
        ),
        size: 3_154_679,
        sha256: "b26f5dd86e67f0eb404ae679185e1c49fe546fa9a47b32dee31312f65ccfe764",
        format: ArchiveFormat::Zip,
        members: &[dll!("nvidia/cu13/bin/x86_64/", "cudart64_13.dll", RuntimeCuda, 555_120)],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_cudnn_cu13-9.24.0.43-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "31/23/1dd3aa15cc4ab62c8fc88f8049ef137bc44c17892f5577bc80d994941f77/nvidia_cudnn_cu13-9.24.0.43-py3-none-win_amd64.whl"
        ),
        size: 412_314_771,
        sha256: "67a7273b5cf062f9446fd76cf464351a1c0f66501e6cd78f6675c0d604d8ac87",
        format: ArchiveFormat::Zip,
        members: &[
            dll!("nvidia/cudnn/bin/", "cudnn64_9.dll", RuntimeCuda, 267_888),
            dll!("nvidia/cudnn/bin/", "cudnn_adv64_9.dll", RuntimeCuda, 106_547_312),
            dll!("nvidia/cudnn/bin/", "cudnn_cnn64_9.dll", RuntimeCuda, 1_532_528),
            dll!("nvidia/cudnn/bin/", "cudnn_engines_precompiled64_9.dll", RuntimeCuda, 221_832_304),
            dll!("nvidia/cudnn/bin/", "cudnn_engines_runtime_compiled64_9.dll", RuntimeCuda, 31_745_136),
            dll!("nvidia/cudnn/bin/", "cudnn_engines_tensor_ir64_9.dll", RuntimeCuda, 155_248),
            dll!("nvidia/cudnn/bin/", "cudnn_ext64_9.dll", RuntimeCuda, 130_160),
            dll!("nvidia/cudnn/bin/", "cudnn_graph64_9.dll", RuntimeCuda, 110_908_016),
            dll!("nvidia/cudnn/bin/", "cudnn_heuristic64_9.dll", RuntimeCuda, 58_741_360),
            dll!("nvidia/cudnn/bin/", "cudnn_ops64_9.dll", RuntimeCuda, 36_770_416),
        ],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_cufft-12.2.0.57-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "b2/48/4a943a66093ec0e9e077bf584462d35d9feed297a76078a78582841985f2/nvidia_cufft-12.2.0.57-py3-none-win_amd64.whl"
        ),
        size: 217_463_602,
        sha256: "89b78b2b60d6ca1fb7dab7d1a4af135d69d586d18a216ca84e51db5901cd41d0",
        format: ArchiveFormat::Zip,
        members: &[
            dll!("nvidia/cu13/bin/x86_64/", "cufft64_12.dll", RuntimeCuda, 290_169_456),
            dll!("nvidia/cu13/bin/x86_64/", "cufftw64_12.dll", RuntimeCuda, 201_328),
        ],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_curand-10.4.2.66-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "14/e4/523ea56942c34395f2bafea23c734785d7f7f52680e4fe6b0103404f09a5/nvidia_curand-10.4.2.66-py3-none-win_amd64.whl"
        ),
        size: 55_524_944,
        sha256: "d74b0afb1da0d78c777b11141d2d539dc224126eb6f5b2fe9c1746aa45630460",
        format: ArchiveFormat::Zip,
        members: &[dll!("nvidia/cu13/bin/x86_64/", "curand64_10.dll", RuntimeCuda, 59_196_016)],
    }),
    Item::Archive(ArchiveSpec {
        name: "nvidia_nvjitlink-13.2.86-py3-none-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "10/7c/8466924afbb9b555ae648a0d52f7305d7aca14646f12160ea34c4674ad19/nvidia_nvjitlink-13.2.86-py3-none-win_amd64.whl"
        ),
        size: 36_792_916,
        sha256: "a00bce228c75c569ba0be19c4adb1f463e2ba74e18d49f851803e02517c4b447",
        format: ArchiveFormat::Zip,
        members: &[dll!("nvidia/cu13/bin/x86_64/", "nvJitLink_130_0.dll", RuntimeCuda, 88_482_416)],
    }),
    Item::Archive(ArchiveSpec {
        name: "onnxruntime_gpu-1.28.0-cp311-cp311-win_amd64.whl",
        url: concat!(
            "https://files.pythonhosted.org/packages/",
            "d1/1b/a634783c2455cca7c66261dc4e3e16f4058047b79679925737a30dd4c76e/onnxruntime_gpu-1.28.0-cp311-cp311-win_amd64.whl"
        ),
        size: 241_446_409,
        sha256: "d5004c1d38da77970d4534e2e20e34ade9c4fb167bfc685a9843d2863a58122a",
        format: ArchiveFormat::Zip,
        members: &[
            dll!("onnxruntime/capi/", "onnxruntime.dll", RuntimeOrt, 17_386_296),
            dll!("onnxruntime/capi/", "onnxruntime_providers_cuda.dll", RuntimeOrt, 265_171_296),
            dll!("onnxruntime/capi/", "onnxruntime_providers_shared.dll", RuntimeOrt, 21_816),
        ],
    }),
];

/// Where the runtime wheels come from (the start of every runtime archive URL).
pub const RUNTIME_HOST: &str = PYPI;

// ---------------------------------------------------------------------------------------------
// components
// ---------------------------------------------------------------------------------------------

/// The id of the AI libraries component.
pub const RUNTIME_ID: &str = "runtime";

/// Every component, in the order the setup guide lists them.
pub const CATALOG: &[Component] = &[
    Component {
        id: RUNTIME_ID,
        name: "AI libraries",
        what_for: "The files every AI feature runs on (with an NVIDIA graphics card). Plain editing doesn't need them.",
        features: &["Every AI feature"],
        commands: &[],
        tier: Tier::RequiredForAi,
        licence: None,
        needs: &[],
        needs_nvidia: true,
        items: RUNTIME,
        small_card_items: None,
    },
    Component {
        id: "captions",
        name: "Auto captions",
        what_for: "Turns speech into captions, and finds words to cut.",
        features: &["Auto Captions", "Remove Filler Words", "Transcript editing"],
        commands: &["captions.generate", "edit.removeFillers"],
        tier: Tier::Recommended,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: CAPTIONS,
        small_card_items: None,
    },
    Component {
        id: "voice-isolation",
        name: "Voice isolation",
        what_for: "Separates voices from background noise and music.",
        features: &["Voice Isolation (Fast)", "Dub to English (keeps the background)"],
        commands: &["effect.apply"],
        tier: Tier::Recommended,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: false,
        items: VOICE_ISOLATION,
        small_card_items: None,
    },
    Component {
        id: "interpolation",
        name: "Smooth slow motion",
        what_for: "Makes new in-between frames for smooth slow motion and frame rate changes.",
        features: &["AI Interpolation", "Frame Blending: AI"],
        commands: &["footage.setAiProcessing", "layer.retimeToTime"],
        tier: Tier::Recommended,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: INTERPOLATION,
        small_card_items: None,
    },
    Component {
        id: "upscale",
        name: "Upscaling",
        what_for: "Doubles the size of small or low-resolution video.",
        features: &["AI Upscale"],
        commands: &["comp.upscale", "footage.setAiProcessing"],
        tier: Tier::Recommended,
        licence: Some(NON_COMMERCIAL),
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: UPSCALE,
        small_card_items: None,
    },
    Component {
        id: "faces",
        name: "Face finder",
        what_for: "Finds faces so they can be blurred, tracked or kept in frame.",
        features: &["Blur Faces", "Auto Reframe (faces)", "Face Tracking"],
        commands: &["layer.autoFaceBlur", "faceblur.analyze", "layer.autoReframe"],
        tier: Tier::Recommended,
        licence: None,
        needs: &[],
        needs_nvidia: false,
        items: FACES,
        small_card_items: None,
    },
    Component {
        id: "captions-small",
        name: "Auto captions (small)",
        what_for: "A smaller, less accurate captions model for slow connections or small disks.",
        features: &["Auto Captions (Small model)"],
        commands: &["captions.generate"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: CAPTIONS_SMALL,
        small_card_items: None,
    },
    Component {
        id: "word-timing",
        name: "Exact word timing",
        what_for: "Lines each caption word up with the speech exactly.",
        features: &["Auto Captions: Exact word timing"],
        commands: &["captions.generate"],
        tier: Tier::Later,
        licence: Some(NON_COMMERCIAL),
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: WORD_TIMING,
        small_card_items: None,
    },
    Component {
        id: "translate",
        name: "Translate to English",
        what_for: "Turns speech in other languages into English captions.",
        features: &["Translate Captions to English", "Dub to English"],
        commands: &["captions.translate", "captions.dubToEnglish"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: TRANSLATE_LARGE,
        small_card_items: Some(TRANSLATE_MEDIUM),
    },
    Component {
        id: "dub-voice",
        name: "English voice",
        what_for: "Reads captions, titles and English dubs aloud in a natural voice.",
        features: &["Dub to English", "Read Text Aloud"],
        commands: &["captions.dubToEnglish", "captions.readAloud"],
        tier: Tier::Later,
        licence: None,
        needs: &["translate", RUNTIME_ID],
        needs_nvidia: false,
        items: DUB_VOICE,
        small_card_items: None,
    },
    Component {
        id: "speakers",
        name: "Speaker finder",
        what_for: "Tells different speakers apart in captions.",
        features: &["Find Speakers"],
        commands: &["captions.findSpeakers"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: SPEAKERS,
        small_card_items: None,
    },
    Component {
        id: "scene-cuts",
        name: "Scene cut finder",
        what_for: "Finds the cuts between shots in a video.",
        features: &["Scene Edit Detection (AI)"],
        commands: &["layer.sceneEditDetection"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: SCENE_CUTS,
        small_card_items: None,
    },
    Component {
        id: "matte",
        name: "AI matte",
        what_for: "Cuts drawn and animated characters out of the background.",
        features: &["AI Matte", "Roto Brush: Animation matte"],
        commands: &["effect.apply"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        // One picture a click: fast enough on the processor.
        needs_nvidia: false,
        items: MATTE,
        small_card_items: None,
    },
    Component {
        id: "objects",
        name: "Object finder",
        what_for: "Finds people, cars, animals and other objects in a video.",
        features: &["Detect Objects", "Auto Reframe (objects)", "Remove Background: Subject", "Remove Background: Person"],
        commands: &["detect.run", "layer.autoReframe", "clip.removeBackground", "cutout.auto"],
        tier: Tier::Later,
        licence: Some("GPL-3.0 model: free to use; sharing it brings GPL terms."),
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: OBJECTS,
        small_card_items: None,
    },
    Component {
        id: "roto",
        name: "Roto Brush model",
        what_for: "Makes Roto Brush selections cleaner and steadier.",
        features: &["Roto Brush"],
        commands: &["roto.propagate"],
        tier: Tier::Later,
        licence: None,
        needs: &[],
        needs_nvidia: false,
        items: ROTO,
        small_card_items: None,
    },
    Component {
        id: "voice-isolation-best",
        name: "Voice isolation (best)",
        what_for: "The slower, cleaner way to separate voices from music.",
        features: &["Voice Isolation (Best)"],
        commands: &["effect.apply"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: true,
        items: VOICE_ISOLATION_BEST,
        small_card_items: None,
    },
    Component {
        id: "cutout",
        name: "Remove background",
        what_for: "Cuts any object out of a video with a click.",
        features: &["Remove Background"],
        commands: &["cutout.auto"],
        tier: Tier::Later,
        licence: None,
        needs: &[RUNTIME_ID],
        needs_nvidia: false,
        items: CUTOUT,
        small_card_items: None,
    },
];

/// The component with `id`.
pub fn component(id: &str) -> Option<&'static Component> {
    CATALOG.iter().find(|c| c.id == id)
}
