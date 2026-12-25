//! Output Module ▸ Encoder (NVIDIA NVENC) and Import ▸ Hardware Accelerated Decoding
//! (NVIDIA NVDEC) over the command API.

use effectcraft_project::render_queue::{OutputFormat, OutputModule, VideoEncoder};
use serde_json::json;

use effectcraft_engine::Session;

fn session() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s
}

#[test]
fn output_module_encoder_choice() {
    let mut s = session();
    let a = s.execute("renderQueue.add", json!({"format": "hevc", "encoder": "nvenc"})).unwrap();
    let om = &s.project.render_queue[0].output;
    assert_eq!((om.format, om.encoder), (OutputFormat::Hevc, VideoEncoder::Nvenc));
    // A named module (here "Custom") shows its name; an unnamed one shows NVENC in its summary.
    let unnamed = OutputModule { name: String::new(), ..om.clone() };
    assert!(unnamed.summary().ends_with(" · NVENC"), "{}", unnamed.summary());
    assert!(om.describe().contains(&("Encoder", "NVIDIA NVENC (GPU)".to_string())));
    let id = a["item"].clone();
    s.execute("renderQueue.setOutputModule", json!({"item": id, "encoder": "software"})).unwrap();
    assert_eq!(s.project.render_queue[0].output.encoder, VideoEncoder::Software);
    assert!(s.execute("renderQueue.setOutputModule", json!({"item": id, "encoder": "quicksync"})).is_err());
    let f = s.execute("renderQueue.formats", json!({})).unwrap();
    assert_eq!(f["encoders"], json!(["auto", "software", "nvenc"])); // auto
    // NVENC doesn't apply to ProRes: no summary or log line.
    s.execute("renderQueue.setOutputModule", json!({"item": id, "encoder": "nvenc", "format": "prores"})).unwrap();
    let om = &s.project.render_queue[0].output;
    let unnamed = OutputModule { name: String::new(), ..om.clone() };
    assert!(!unnamed.summary().contains("NVENC") && !om.describe().iter().any(|(k, _)| *k == "Encoder"));
}

#[test]
fn software_encoder_is_left_out_of_saved_modules() {
    // Projects saved before this change (and modules on Software) read and write the same JSON.
    let om = OutputModule { encoder: VideoEncoder::Software, ..OutputModule::default() }; // the default is Auto
    let j = serde_json::to_value(&om).unwrap();
    assert!(j.get("encoder").is_none(), "{j}");
    let back: OutputModule = serde_json::from_value(j).unwrap();
    assert_eq!(back.encoder, VideoEncoder::Software);
    let nv = OutputModule { encoder: VideoEncoder::Nvenc, ..OutputModule::default() };
    let j = serde_json::to_value(&nv).unwrap();
    assert_eq!(j["encoder"], "Nvenc");
    assert_eq!(serde_json::from_value::<OutputModule>(j).unwrap().encoder, VideoEncoder::Nvenc);
}

#[test]
fn hardware_decode_preference() {
    let mut s = Session::default();
    assert!(s.prefs.import.hardware_decode, "on by default");
    s.execute("prefs.set", json!({"key": "import.hardwareDecode", "value": false})).unwrap();
    assert!(!s.prefs.import.hardware_decode);
    s.execute("prefs.set", json!({"key": "import.hardwareDecode", "value": true})).unwrap();
    assert!(s.prefs.import.hardware_decode);
}

/// Hollistic: Settings ▸ Import ▸ Hardware Decoding is one choice (Automatic, NVIDIA only,
/// Windows, Off); the old switch follows it, still works on its own, and a settings file from before
/// the choice means what it meant (on: Automatic, off: Off).
#[test]
fn hardware_decoder_choice_and_old_settings_files() {
    use effectcraft_engine::prefs::Prefs;
    use effectcraft_render::HardwareDecode;
    let mut s = Session::default();
    assert_eq!(s.prefs.import.hardware_decoder, "auto", "Automatic by default");
    for (which, on) in [("windows", true), ("nvidia", true), ("off", false), ("auto", true)] {
        s.execute("prefs.set", json!({"key": "import.hardwareDecoder", "value": which})).unwrap();
        assert_eq!((s.prefs.import.hardware_decoder.as_str(), s.prefs.import.hardware_decode), (which, on));
    }
    assert!(s.execute("prefs.set", json!({"key": "import.hardwareDecoder", "value": "quicksync"})).is_err());
    // The old switch alone: off is Off, on again is Automatic.
    s.execute("prefs.set", json!({"key": "import.hardwareDecoder", "value": "windows"})).unwrap();
    s.execute("prefs.set", json!({"key": "import.hardwareDecode", "value": false})).unwrap();
    assert_eq!(s.prefs.import.hardware_decoder, "off");
    s.execute("prefs.set", json!({"key": "import.hardwareDecode", "value": true})).unwrap();
    assert_eq!(s.prefs.import.hardware_decoder, "auto");
    // Settings files written before the choice existed.
    let old_off = Prefs::from_json(r#"{"version": 5, "import": {"hardwareDecode": false}}"#);
    assert_eq!((old_off.import.hardware_decoder.as_str(), old_off.import.hardware_decode), ("off", false));
    let old_on = Prefs::from_json(r#"{"version": 5, "import": {"hardwareDecode": true}}"#);
    assert_eq!((old_on.import.hardware_decoder.as_str(), old_on.import.hardware_decode), ("auto", true));
    let new = Prefs::from_json(r#"{"version": 5, "import": {"hardwareDecode": true, "hardwareDecoder": "nvidia"}}"#);
    assert_eq!(new.import.hardware_decoder, "nvidia");
    // What the footage layer is told.
    assert_eq!(HardwareDecode::from_settings(true, "windows"), HardwareDecode::Windows);
    assert_eq!(HardwareDecode::from_settings(false, "auto"), HardwareDecode::Off);
    assert_eq!(HardwareDecode::from_settings(true, "bogus"), HardwareDecode::Auto);
    assert!(HardwareDecode::Auto.nvidia() && HardwareDecode::Auto.windows());
    assert!(!HardwareDecode::Nvidia.windows() && !HardwareDecode::Windows.nvidia());
}

/// A new Output Module encodes on NVENC when the card can (Automatic); a module
/// saved without an `encoder` key (every earlier build's Software) stays Software.
#[test]
fn new_modules_are_automatic_and_old_files_keep_their_encoder() {
    assert_eq!(OutputModule::default().encoder, VideoEncoder::Auto);
    assert_eq!(OutputModule::for_format(OutputFormat::Hevc).encoder, VideoEncoder::Auto);
    // An earlier H.264 module (Software was left out) and an NVENC one, as earlier builds wrote them.
    let mut old = serde_json::to_value(OutputModule::default()).unwrap();
    old.as_object_mut().unwrap().remove("encoder");
    assert_eq!(serde_json::from_value::<OutputModule>(old.clone()).unwrap().encoder, VideoEncoder::Software);
    old["encoder"] = json!("Nvenc");
    assert_eq!(serde_json::from_value::<OutputModule>(old).unwrap().encoder, VideoEncoder::Nvenc);
    // A module JSON with almost nothing in it (the struct-level default) is Software too.
    assert_eq!(serde_json::from_value::<OutputModule>(json!({"format": "H264"})).unwrap().encoder, VideoEncoder::Software);
    // Auto is written out; Software still isn't.
    let j = serde_json::to_value(OutputModule::default()).unwrap();
    assert_eq!(j["encoder"], "Auto");
    assert_eq!(serde_json::from_value::<OutputModule>(j).unwrap().encoder, VideoEncoder::Auto);
    let sw = serde_json::to_value(OutputModule { encoder: VideoEncoder::Software, ..OutputModule::default() }).unwrap();
    assert!(sw.get("encoder").is_none(), "{sw}");
    // Built-in templates take the new default; a saved user template keeps what it stored.
    let t = effectcraft_project::render_templates::RenderTemplates::default();
    let h264 = t.output_module("H.264 - Match Render Settings - Auto").unwrap();
    assert_eq!(h264.encoder, VideoEncoder::Auto);
    let mut saved = serde_json::to_value(&h264).unwrap();
    saved.as_object_mut().unwrap().remove("encoder");
    saved["name"] = json!("Mine");
    let user: effectcraft_project::render_templates::RenderTemplates = serde_json::from_value(json!({"output_modules": [saved]})).unwrap();
    assert_eq!(user.output_module("Mine").unwrap().encoder, VideoEncoder::Software);
}

/// renderQueue.add makes an Automatic module; `encoder: auto` sets it; the
/// summary, the settings rows and the save note name it.
#[test]
fn the_automatic_encoder_over_the_command_api() {
    let mut s = session();
    let a = s.execute("renderQueue.add", json!({"format": "h264"})).unwrap();
    let id = a["item"].clone();
    assert_eq!(s.project.render_queue[0].output.encoder, VideoEncoder::Auto);
    s.execute("renderQueue.setOutputModule", json!({"item": id, "encoder": "software"})).unwrap();
    assert_eq!(s.project.render_queue[0].output.encoder, VideoEncoder::Software);
    s.execute("renderQueue.setOutputModule", json!({"item": id, "encoder": "auto"})).unwrap();
    let om = &s.project.render_queue[0].output;
    assert_eq!(om.encoder, VideoEncoder::Auto);
    let unnamed = OutputModule { name: String::new(), ..om.clone() };
    assert!(!unnamed.summary().contains("NVENC"), "the default adds nothing: {}", unnamed.summary());
    assert!(om.describe().contains(&("Encoder", "Automatic (NVENC when available)".to_string())));
    let (_, dropped) = effectcraft_engine::fork_compat::features(&s.project);
    assert!(dropped.contains(&"Automatic encoder (NVENC when available)"), "{dropped:?}");
    // ProRes: no encoder, nothing to say.
    s.execute("renderQueue.setOutputModule", json!({"item": id, "format": "prores"})).unwrap();
    let (_, dropped) = effectcraft_engine::fork_compat::features(&s.project);
    assert!(!dropped.iter().any(|d| d.contains("encoder")), "{dropped:?}");
}

/// A whole project file as earlier builds wrote it (a render item with three
/// Output Modules: H.264 without an `encoder` key, HEVC with an explicit "Software", AV1 on
/// "Nvenc") opens with the encoders it had, and saves back the same way.
#[test]
fn an_old_project_file_keeps_its_encoders() {
    let mut s = session();
    s.execute("renderQueue.add", json!({"format": "h264"})).unwrap();
    s.execute("render.addOutputModule", json!({"format": "hevc"})).unwrap();
    s.execute("render.addOutputModule", json!({"format": "av1"})).unwrap();
    let mut file: serde_json::Value = serde_json::from_str(&s.project.to_json()).unwrap();
    let item = &mut file["render_queue"][0];
    item["output"].as_object_mut().unwrap().remove("encoder");
    item["extra_outputs"][0]["encoder"] = json!("Software");
    item["extra_outputs"][1]["encoder"] = json!("Nvenc");
    let old = effectcraft_project::Project::from_json(&file.to_string()).expect("the old file opens");
    let it = &old.render_queue[0];
    let got: Vec<_> = it.output_modules().map(|o| (o.format, o.encoder)).collect();
    assert_eq!(got, [(OutputFormat::H264, VideoEncoder::Software), (OutputFormat::Hevc, VideoEncoder::Software), (OutputFormat::Av1, VideoEncoder::Nvenc)]);
    // Saved again: Software is still left out, NVENC kept; nothing becomes Automatic.
    let again: serde_json::Value = serde_json::from_str(&old.to_json()).unwrap();
    let item = &again["render_queue"][0];
    assert!(item["output"].get("encoder").is_none() && item["extra_outputs"][0].get("encoder").is_none(), "{item}");
    assert_eq!(item["extra_outputs"][1]["encoder"], "Nvenc");
    let (_, dropped) = effectcraft_engine::fork_compat::features(&old);
    assert!(!dropped.iter().any(|d| d.contains("Automatic")), "{dropped:?}");
}
