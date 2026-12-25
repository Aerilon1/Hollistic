//! The crate's integration tests, one binary (each module is a former `tests/<name>.rs`).

mod aac_end; // Hollistic: H1
mod audio_sample_positions;
mod av1_encoder;
mod banding;
mod exr_scene_linear;
mod h264_gpu_yuv;
mod hevc_av1_roundtrip;
mod hevc_encoder;
#[cfg(not(target_arch = "wasm32"))]
mod mov_audio_sample_positions;
mod mov_field_order;
mod movie_bytes;
mod movie_color;
mod ms_rounded_footage;
#[cfg(not(target_arch = "wasm32"))]
mod native_audio_sample_positions;
mod opus_roundtrip;
mod partial_output;
mod prores_color;
mod render_settings;
mod roundtrip;
mod targa_sequence;
mod uncompressed_mov;
mod vp9_roundtrip;
// The fork's own tests (`ai_upscale` stays a separate binary: its processor is process-wide).
mod canvas_recycle; // takes `overlap::PIPELINE`: it sets the stream's workers
mod chapters;
mod crop_resize; // takes `overlap::PIPELINE`: it needs the overlapped pipeline
mod decode_ahead;
mod decode_notes;
mod fanout; // takes `overlap::PIPELINE`: it needs the overlapped pipeline
mod frame_budget; // takes `overlap::PIPELINE`: it sets the stream's workers
mod gif_loop;
mod gpu_fallback;
mod inflight; // takes `overlap::PIPELINE`: it sets the GPU frames in flight
mod loudness; // takes `overlap::PIPELINE`: both set the process-wide pipeline switches
mod nvenc; // NVENC output
mod overlap;
mod recording; // Hollistic: the recorder's movie writer
mod segment_rates;
mod solo_tracks;
mod stale_files;
mod ten_bit;
mod warm_cache;
mod worker_conversion; // takes `overlap::PIPELINE`: it sets the conversion switch
