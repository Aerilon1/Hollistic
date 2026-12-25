//! `models manifest / copy` over a fake `check` reply and a scratch folder.

use std::path::{Path, PathBuf};

use effectcraft_aibridge::setup::file_sha256;
use effectcraft_aibridge::setup::models::{self, FRAME_WEIGHTS};
use effectcraft_ml_protocol::{CheckReply, ModelKind, ModelStatus};

const GB: u64 = 1 << 30;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-models-copy-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A registry entry whose file is `body` at `dir/file`.
fn entry(dir: &Path, id: &str, file: &str, body: &str, frame: bool) -> ModelStatus {
    let p = dir.join(file);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, body).unwrap();
    ModelStatus {
        id: id.into(),
        file: file.into(),
        kind: ModelKind::Onnx,
        size: body.len() as u64,
        present: true,
        path: Some(p.display().to_string()),
        sha256: file_sha256(&p).unwrap(),
        frame_weights: frame,
        ..ModelStatus::default()
    }
}

fn absent(id: &str) -> ModelStatus {
    ModelStatus { id: id.into(), file: format!("{id}.bin"), size: 5, downloadable: true, sha256: "0".repeat(64), ..ModelStatus::default() }
}

fn whisper_reply(models: &Path) -> CheckReply {
    CheckReply {
        models_dir: Some(models.display().to_string()),
        models: vec![
            entry(models, "whisper-large-v3-turbo", "whisper/large-v3-turbo/model.safetensors", "weights", false),
            entry(models, "whisper-large-v3-turbo-tokenizer", "whisper/large-v3-turbo/tokenizer.json", "{}", false),
            entry(models, "whisper-small", "whisper/small/model.safetensors", "other variant", false),
        ],
        ..CheckReply::default()
    }
}

#[test]
fn captions_need_only_the_default_whisper_and_its_tokenizer() {
    let d = scratch("manifest");
    let m = models::manifest(&whisper_reply(&d.join("m")), Some(6 * GB), &["captions".into()]).unwrap();
    let ids: Vec<&str> = m.files().iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["whisper-large-v3-turbo", "whisper-large-v3-turbo-tokenizer"]);
    assert!(m.missing().is_empty());
    assert_eq!(m.bytes_present(), 9);
    assert!(models::manifest(&CheckReply::default(), None, &["nope".into()]).is_err());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn unknown_and_absent_files_are_missing_and_block_a_copy() {
    let d = scratch("missing");
    let mut reply = whisper_reply(&d.join("m"));
    reply.models[1] = absent("whisper-large-v3-turbo-tokenizer");
    let m = models::manifest(&reply, None, &["captions".into()]).unwrap();
    assert_eq!(m.missing().len(), 1);
    let err = models::copy(&m, &d.join("out"), &mut |_| {}).unwrap_err();
    assert!(err.contains("missing here") && err.contains("whisper-large-v3-turbo-tokenizer"), "{err}");
    assert!(!d.join("out").exists());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn copy_lays_out_frame_weights_checks_hashes_and_skips_what_is_there() {
    let d = scratch("copy");
    let (models_dir, fw) = (d.join("m"), d.join("fw"));
    let mut reply = whisper_reply(&models_dir);
    reply.frame_weights_dir = Some(fw.display().to_string());
    reply.models.push(entry(&fw, "compact-fp16", "compact/compact-fp16.onnx", "compact", true));
    let m = models::manifest(&reply, None, &["captions".into(), "upscale".into()]).unwrap();
    let out = d.join("out");
    let r = models::copy(&m, &out, &mut |_| {}).unwrap();
    assert_eq!((r.copied, r.skipped), (3, 0));
    assert_eq!(std::fs::read_to_string(out.join("whisper/large-v3-turbo/tokenizer.json")).unwrap(), "{}");
    assert_eq!(std::fs::read_to_string(out.join(FRAME_WEIGHTS).join("compact/compact-fp16.onnx")).unwrap(), "compact");
    assert!(!out.join("whisper/small").exists(), "only the chosen variant is copied");
    let again = models::copy(&m, &out, &mut |_| {}).unwrap();
    assert_eq!((again.copied, again.skipped), (0, 3));
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn copy_refuses_a_damaged_source_and_paths_outside_the_models_folders() {
    let d = scratch("refuse");
    let mut reply = whisper_reply(&d.join("m"));
    // Same size, different bytes: the registry's SHA-256 no longer matches.
    std::fs::write(d.join("m/whisper/large-v3-turbo/tokenizer.json"), "[]").unwrap();
    let m = models::manifest(&reply, None, &["captions".into()]).unwrap();
    let err = models::copy(&m, &d.join("out1"), &mut |_| {}).unwrap_err();
    assert!(err.contains("SHA-256"), "{err}");
    assert!(!d.join("out1/whisper/large-v3-turbo/tokenizer.json").exists());
    assert!(!d.join("out1/whisper/large-v3-turbo/tokenizer.json.part").exists());

    // A file the worker found elsewhere (another program's folder) is never read.
    let elsewhere = d.join("elsewhere");
    reply.models[1] = entry(&elsewhere, "whisper-large-v3-turbo-tokenizer", "tokenizer.json", "{}", false);
    let m = models::manifest(&reply, None, &["captions".into()]).unwrap();
    let err = models::copy(&m, &d.join("out2"), &mut |_| {}).unwrap_err();
    assert!(err.contains("outside"), "{err}");

    // A registry path that climbs out of the destination.
    reply.models[1] = entry(&d.join("m"), "whisper-large-v3-turbo-tokenizer", "t.json", "{}", false);
    reply.models[1].file = "../escape.json".into();
    let m = models::manifest(&reply, None, &["captions".into()]).unwrap();
    assert!(models::copy(&m, &d.join("out3"), &mut |_| {}).unwrap_err().contains("bad registry path"));
    let _ = std::fs::remove_dir_all(d);
}

/// A destination inside this PC's models or frame weights folder (or the
/// folder itself, or a junction into it) is refused before anything is written: the copy would
/// write into the folder it reads from.
#[test]
fn copy_refuses_a_destination_inside_the_models_folders() {
    let d = scratch("inside");
    let (models_dir, fw) = (d.join("m"), d.join("fw"));
    let mut reply = whisper_reply(&models_dir);
    reply.frame_weights_dir = Some(fw.display().to_string());
    reply.models.push(entry(&fw, "compact-fp16", "compact/compact-fp16.onnx", "compact", true));
    let m = models::manifest(&reply, None, &["captions".into(), "upscale".into()]).unwrap();
    for to in [models_dir.clone(), models_dir.join("copy"), fw.join("x").join("y"), d.join("m").join(".").join("z")] {
        let err = models::copy(&m, &to, &mut |_| {}).unwrap_err();
        assert!(err.contains("inside"), "{}: {err}", to.display());
    }
    assert!(!models_dir.join("copy").exists() && !fw.join("x").exists() && !models_dir.join(FRAME_WEIGHTS).exists(), "nothing written");
    // Next to the models folder is fine.
    assert_eq!(models::copy(&m, &d.join("m-copy"), &mut |_| {}).unwrap().copied, 3);
    let _ = std::fs::remove_dir_all(d);
}

/// Remove Background's set carries the chosen model's memory graphs (propagation,
/// installed by hand), so the other PC tracks objects instead of falling back.
#[test]
fn cutout_carries_its_memory_graphs() {
    let m = models::manifest(&CheckReply::default(), Some(6 * GB), &["cutout".into()]).unwrap();
    let ids: Vec<&str> = m.files().iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["sam2.1-base-plus-encoder", "sam2.1-base-plus-decoder", "sam2.1-base-plus-memory-encoder", "sam2.1-base-plus-memory-attention"]);
}
