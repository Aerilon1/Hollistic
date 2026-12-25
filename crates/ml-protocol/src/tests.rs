use super::*;
use serde_json::json;

fn round_trip(m: &Message) -> Message {
    let line = m.to_line().unwrap();
    assert!(!line.contains('\n'), "{line}");
    Message::parse(&line).unwrap()
}

#[test]
fn requests_round_trip() {
    let requests = [
        Command::Hello(HelloParams::default()),
        Command::Unload(UnloadParams { models: None, force: false }),
        Command::Unload(UnloadParams { models: Some(vec!["whisper-tiny".into()]), force: true }),
        Command::Pin(PinParams { models: vec!["qwen3-tts-1.7b-base".into()], reason: "Speech Studio".into() }),
        Command::Unpin(UnpinParams { models: None, reason: Some("Speech Studio".into()) }),
        Command::Preload(PreloadParams { models: vec!["whisper-large-v3-turbo".into(), "mms-fa".into()] }),
        Command::Keep(KeepParams { keep: true }),
        Command::Queue(QueueParams {}),
        Command::Memory(MemoryParams {}),
        Command::Check(CheckParams { models: None, verify: false }),
        Command::Check(CheckParams { models: Some(vec!["a".into(), "b".into()]), verify: true }),
        Command::Download(DownloadParams { model: "a".into(), mirror: Some("http://127.0.0.1:1/w".into()) }),
        Command::Moblur(Params::default()),
        // Mattes and boxes.
        Command::Segment(SegmentParams { input: "f.bin".into(), width: 64, height: 36, count: 2, out: "m.bin".into(), ..SegmentParams::default() }),
        Command::Detect(DetectParams { input: "f.bin".into(), width: 64, height: 36, ..DetectParams::default() }),
        Command::Detect(DetectParams {
            model: Some("yolov9-c".into()),
            input: "f.bin".into(),
            width: 64,
            height: 36,
            count: 3,
            confidence: 0.5,
            iou: 0.6,
            max_detections: 7,
            classes: vec![0, 16],
            half: false,
        }),
        Command::Cuts(CutsParams { model: Some("maxxvit".into()), input: "f.bin".into(), width: 224, height: 224, count: 9, half: false }),
        Command::Cuts(CutsParams { model: None, input: "f.bin".into(), width: 64, height: 36, count: 2, half: true }),
        Command::Dedup(DedupParams { model: None, input: "f.bin".into(), width: 512, height: 288, count: 17, threshold: 0.125 }),
        Command::Interp(InterpParams {
            model: Some("rife4.22".into()),
            width: 8,
            height: 4,
            channels: 4,
            a: Some("a.bin".into()),
            b: None,
            a_key: Some(u64::MAX),
            b_key: Some(7),
            t: vec![0.25, 0.5],
            out: vec!["o1.bin".into(), "o2.bin".into()],
            half: false,
            ensemble: true,
            scale: Some(0.5),
            dynamic_scale: true,
            flow_file: Some("f.bin".into()),
            flow_format: Some(FlowFormat::I16),
            flow_replace: Some(FlowReplace::FlowOnly),
        }),
        Command::Upscale(UpscaleParams {
            model: Some("compact".into()),
            factor: 4,
            width: 8,
            height: 4,
            channels: 4,
            input: "i.bin".into(),
            out: "o.bin".into(),
            format: FrameFormat::F16,
            half: false,
            sequence: None,
        }),
        // restoration.
        Command::Restore(RestoreParams {
            models: vec!["scunet".into(), "dpir".into()],
            width: 8,
            height: 4,
            channels: 4,
            input: "i.bin".into(),
            out: "o.bin".into(),
            format: FrameFormat::F16,
            half: false,
            strength: vec![0.5, 0.1],
        }),
    ];
    for (i, command) in requests.into_iter().enumerate() {
        let m = Message::Request(Request { sched: None, id: i as u64 + 1, command });
        assert_eq!(round_trip(&m), m);
    }
    assert_eq!(round_trip(&Message::Cancel { job: 9 }), Message::Cancel { job: 9 });
    assert_eq!(round_trip(&Message::Quit), Message::Quit);
}

#[test]
fn every_command_name_parses_and_names_itself() {
    for name in Command::NAMES {
        let line =
            json!({"id": 3, "cmd": name, "model": "m", "frames": [], "masks": [], "keep": false, "reference": "r.wav", "inputs": "a.wav", "audio": "a.wav", "segments": [], "spans": [], "text": "t", "output": "o.wav", "width": 1, "height": 1, "t": 0.5, "out": "o.bin", "input": "i.bin", "count": 1}).to_string();
        let Message::Request(r) = Message::parse(&line).unwrap() else { panic!("{name}") };
        assert_eq!(r.id, 3);
        assert_eq!(r.command.name(), *name);
    }
}

#[test]
fn wire_shapes_match_the_documented_envelope() {
    let m = Message::Request(Request { sched: None, id: 4, command: Command::Download(DownloadParams { model: "x".into(), mirror: None }) });
    let v: Value = serde_json::from_str(&m.to_line().unwrap()).unwrap();
    assert_eq!(v, json!({"id": 4, "cmd": "download", "model": "x"}));
    let v: Value =
        serde_json::from_str(&Message::Request(Request { sched: None, id: 1, command: Command::Hello(HelloParams::default()) }).to_line().unwrap()).unwrap();
    assert_eq!(v, json!({"id": 1, "cmd": "hello"}));
    let e = Event::error(Some(4), ErrorKind::MissingModel, "nope");
    assert_eq!(serde_json::to_value(&e).unwrap(), json!({"event": "error", "id": 4, "error": "nope", "kind": "missing_model"}));
    let p = Event::Progress(Progress { id: 4, fraction: 0.5, message: "Downloading".into(), bytes: Some(5), total: Some(10), queued: None, cutout: None });
    assert_eq!(serde_json::to_value(&p).unwrap(), json!({"event": "progress", "id": 4, "fraction": 0.5, "message": "Downloading", "bytes": 5, "total": 10}));
    assert_eq!(serde_json::to_value(Event::Cancelled(Cancelled { id: 4 })).unwrap(), json!({"event": "cancelled", "id": 4}));
    assert_eq!(
        serde_json::to_value(Event::Ready(Ready { pid: 1, protocol: PROTOCOL, ..Ready::default() })).unwrap(),
        json!({"event": "ready", "pid": 1, "protocol": 1})
    );
}

#[test]
fn events_round_trip() {
    let hello = HelloReply {
        protocol: PROTOCOL,
        pid: 12,
        device: "cuda:Test GPU".into(),
        cuda_build: true,
        vram: Some(Vram { total: 16, free: 8 }),
        ort: OrtInfo { available: true, version: Some("1.28.0".into()), cuda: true, error: None },
        versions: Versions { worker: "0.7.0".into(), candle: "0.11".into(), ort: "2.0.0-rc.13".into(), onnxruntime: Some("1.28.0".into()) },
        models_dir: Some("C:/m".into()),
        idle_secs: 300,
        loaded: vec!["a".into()],
        ..HelloReply::default()
    };
    let events = [
        Event::Ready(Ready { pid: 1, protocol: PROTOCOL, ..Ready::default() }),
        Event::Progress(Progress {
            id: 2,
            fraction: -1.0,
            message: String::new(),
            bytes: None,
            total: None,
            queued: Some(Queued { position: 1, ahead: 2 }),
            cutout: None,
        }),
        Event::done(3, &hello).unwrap(),
        Event::done(4, &UnloadReply { unloaded: vec!["x".into()] }).unwrap(),
        Event::done(5, &KeepReply { keep: true }).unwrap(),
        Event::done(
            6,
            &CheckReply {
                device: "cpu".into(),
                models: vec![ModelStatus { id: "m".into(), kind: ModelKind::TorchPickle, present: true, verified: Some(false), ..ModelStatus::default() }],
                ..CheckReply::default()
            },
        )
        .unwrap(),
        Event::done(7, &DownloadReply { model: "m".into(), path: "p".into(), bytes: 3, sha256: "ab".into(), already: false }).unwrap(),
        Event::error(None, ErrorKind::BadRequest, "not JSON"),
        Event::error(Some(8), ErrorKind::Oom, "out of memory"),
        Event::Cancelled(Cancelled { id: 9 }),
        Event::Log(Log { text: "hi".into() }),
    ];
    for e in events {
        let line = e.to_line().unwrap();
        assert_eq!(Event::parse(&line), e, "{line}");
    }
    let Event::Done(d) = Event::done(3, &hello).unwrap() else { panic!() };
    assert_eq!(d.decode::<HelloReply>().unwrap(), hello);
}

#[test]
fn final_events_and_ids() {
    assert!(Event::Done(Done { id: 1, result: Value::Null }).is_final());
    assert!(Event::Cancelled(Cancelled { id: 1 }).is_final());
    assert!(Event::error(Some(1), ErrorKind::Internal, "x").is_final());
    assert!(!Event::error(None, ErrorKind::BadRequest, "x").is_final());
    assert!(!Event::Progress(Progress { id: 1, ..Progress::default() }).is_final());
    assert_eq!(Event::Progress(Progress { id: 5, ..Progress::default() }).id(), Some(5));
    assert_eq!(Event::Log(Log { text: String::new() }).id(), None);
}

#[test]
fn older_and_newer_peers_are_tolerated() {
    // The earlier bridges' error events had no kind; a newer worker may send kinds we don't know.
    assert_eq!(Event::parse(r#"{"event":"error","id":2,"error":"x"}"#), Event::error(Some(2), ErrorKind::Internal, "x"));
    assert_eq!(Event::parse(r#"{"event":"error","id":2,"error":"x","kind":"gpu_on_fire"}"#), Event::error(Some(2), ErrorKind::Internal, "x"));
    // Unknown fields are ignored.
    let Message::Request(r) = Message::parse(r#"{"id":1,"cmd":"keep","keep":true,"future":[1,2]}"#).unwrap() else { panic!() };
    assert_eq!(r.command, Command::Keep(KeepParams { keep: true }));
    assert!(matches!(Event::parse(r#"{"event":"done","id":1,"result":{"keep":false,"extra":1}}"#), Event::Done(_)));
    // Not an event: a log line.
    assert_eq!(Event::parse("Traceback (most recent call last):"), Event::Log(Log { text: "Traceback (most recent call last):".into() }));
    assert!(matches!(Event::parse(r#"{"event":"exit"}"#), Event::Log(_)));
}

#[test]
fn bad_lines_say_why_and_keep_the_id() {
    let e = Message::parse("{oops").unwrap_err();
    assert_eq!(e.id, None);
    assert!(e.message.starts_with("not JSON"), "{e}");
    let e = Message::parse(r#"{"id":5,"cmd":"teleport"}"#).unwrap_err();
    assert_eq!(e.id, Some(5));
    assert!(e.message.contains("unknown command"), "{e}");
    let e = Message::parse(r#"{"id":6,"cmd":"download"}"#).unwrap_err();
    assert_eq!(e.id, Some(6));
    assert!(e.message.contains("model"), "{e}");
    let e = Message::parse(r#"{"cmd":"hello"}"#).unwrap_err();
    assert!(e.message.contains("id"), "{e}");
    assert!(Message::parse(r#"{"cmd":"cancel"}"#).is_err());
    assert!(Message::parse(r#"{"id":1}"#).is_err());
    assert!(Message::parse(r#"[1,2]"#).is_err());
    let e = Message::parse(r#"{"id":7,"cmd":"keep","keep":"yes"}"#).unwrap_err();
    assert_eq!(e.id, Some(7));
}

#[test]
fn error_kinds_spell_like_the_docs() {
    for (k, s) in
        [(ErrorKind::Oom, "oom"), (ErrorKind::MissingModel, "missing_model"), (ErrorKind::BadRequest, "bad_request"), (ErrorKind::Internal, "internal")]
    {
        assert_eq!(serde_json::to_value(k).unwrap(), json!(s));
        assert_eq!(serde_json::from_value::<ErrorKind>(json!(s)).unwrap(), k);
        assert_eq!(k.to_string(), s);
    }
}

#[test]
fn similarity_takes_paths_spans_and_one_or_many_inputs() {
    let parse = |v: Value| match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Similarity(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    let one = parse(json!({"id": 1, "cmd": "similarity", "reference": "ref.wav", "inputs": "take.wav"}));
    assert_eq!(one.reference, AudioRef::Path("ref.wav".into()));
    assert_eq!(one.inputs, vec![AudioRef::Path("take.wav".into())]);
    let many = parse(
        json!({"id": 2, "cmd": "similarity", "reference": {"path": "ref.wav", "start": 1.5}, "inputs": ["a.wav", {"path": "b.wav", "start": 0.0, "end": 2.0}]}),
    );
    assert_eq!(many.reference.span(), (Some(1.5), None));
    assert_eq!(many.reference.path(), "ref.wav");
    assert_eq!(many.inputs[1], AudioRef::Span { path: "b.wav".into(), start: Some(0.0), end: Some(2.0) });
    // Serialised back: a list, plain paths stay strings.
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Similarity(many.clone()) }).to_line().unwrap();
    let v: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["inputs"][0], json!("a.wav"));
    assert_eq!(v["reference"], json!({"path": "ref.wav", "start": 1.5}));
    assert_eq!(parse(v), many);
    // Missing fields are a bad request that keeps the id.
    let e = Message::parse(&json!({"id": 9, "cmd": "similarity", "inputs": []}).to_string()).unwrap_err();
    assert_eq!(e.id, Some(9));
    let reply: SimilarityReply = serde_json::from_value(json!({"scores": [0.5, -0.1], "model": "ecapa-voxceleb"})).unwrap();
    assert_eq!(reply.scores, vec![0.5, -0.1]);
    assert!(!reply.cached);
}

#[test]
fn recognise_and_transcribe_shapes() {
    let parse = |v: Value| match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p) | Command::Transcribe(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    // Only the audio is required.
    let p = parse(json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}));
    assert_eq!(p.audio, AudioRef::Path("clip.wav".into()));
    assert!(p.model.is_none() && p.language.is_none() && p.hotwords.is_empty() && !p.verbatim && p.hint.is_none() && p.vad.is_none());
    let full = json!({"id": 2, "cmd": "transcribe", "audio": {"path": "c.wav", "start": 4.0}, "model": "small", "language": "de",
        "hotwords": ["Quilter"], "verbatim": true, "hint": "", "vad": false, "fallback": false});
    let p = parse(full.clone());
    assert_eq!(
        (p.model.as_deref(), p.language.as_deref(), p.hint.as_deref(), p.vad, p.fallback),
        (Some("small"), Some("de"), Some(""), Some(false), Some(false))
    );
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Transcribe(p) }).to_line().unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap(), full);
    assert_eq!(Message::parse(&json!({"id": 3, "cmd": "recognise"}).to_string()).unwrap_err().id, Some(3));
    // Replies: camelCase, the captions recogniser's field names; missing fields default.
    let reply = RecogniseReply {
        language: "en".into(),
        language_probability: 0.99,
        engine: "whisper large-v3-turbo".into(),
        model: "whisper-large-v3-turbo".into(),
        words: vec![RWord { text: "Hi.".into(), start: 0.5, end: 0.9, conf: 0.8, seg: 0 }],
        segments: vec![RSegment { start: 0.4, end: 1.0, text: "Hi.".into(), no_speech: 0.01, avg_logprob: -0.2, compression: 1.1, temperature: 0.0 }],
        duration: 2.0,
        speech: 1.4,
        timings: None,
        ..RecogniseReply::default()
    };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!(v["languageProbability"], json!(0.99f32));
    assert_eq!(v["segments"][0]["noSpeech"], json!(0.01f32));
    assert_eq!(v["segments"][0]["avgLogprob"], json!(-0.2f32));
    assert_eq!(v["words"][0], json!({"text": "Hi.", "start": 0.5, "end": 0.9, "conf": 0.8f32, "seg": 0}));
    assert_eq!(serde_json::from_value::<RecogniseReply>(v).unwrap(), reply);
    let t: TranscribeReply = serde_json::from_value(json!({"text": "Hi."})).unwrap();
    assert_eq!(t.text, "Hi.");
}

// The optional stage timings.
#[test]
fn timings_are_optional_in_requests_and_replies() {
    // A request without `timings` parses as before, with the flag off, and serialises without it.
    let p = match Message::parse(&json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}).to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    assert!(!p.timings);
    let line = Message::Request(Request { sched: None, id: 1, command: Command::Recognise(p) }).to_line().unwrap();
    assert!(!line.contains("timings"), "{line}");
    let a = match Message::parse(&json!({"id": 2, "cmd": "align", "audio": "a.wav", "segments": []}).to_string()).unwrap() {
        Message::Request(Request { command: Command::Align(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    assert!(!a.timings);
    // With the flag on, the request carries it.
    let on = match Message::parse(&json!({"id": 3, "cmd": "recognise", "audio": "clip.wav", "timings": true}).to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    assert!(on.timings);
    // A reply with `timings: None` serialises without the key; one without the key parses to None.
    let v = serde_json::to_value(RecogniseReply::default()).unwrap();
    assert!(v.get("timings").is_none(), "{v}");
    let v = serde_json::to_value(AlignReply::default()).unwrap();
    assert!(v.get("timings").is_none(), "{v}");
    assert_eq!(serde_json::from_value::<RecogniseReply>(json!({"language": "en"})).unwrap().timings, None);
    // A reply with timings round-trips.
    let reply = AlignReply { timings: Some(BTreeMap::from([("emission".to_string(), 1.5), ("viterbi".to_string(), 0.25)])), ..AlignReply::default() };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!(v["timings"], json!({"emission": 1.5, "viterbi": 0.25}));
    assert_eq!(serde_json::from_value::<AlignReply>(v).unwrap(), reply);
}

// `align`.
#[test]
fn align_shapes() {
    let v = json!({"id": 4, "cmd": "align", "audio": "piece.wav", "language": "en",
        "segments": [{"start": 1.25, "end": 4.5, "words": ["Mr.", "Quilter"]}, {"words": ["is"]}]});
    let p = match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Align(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    assert_eq!(p.segments.len(), 2);
    assert_eq!((p.segments[0].start, p.segments[0].end), (Some(1.25), Some(4.5)));
    assert_eq!((p.segments[1].start, p.segments[1].end), (None, None));
    let line = Message::Request(Request { sched: None, id: 4, command: Command::Align(p) }).to_line().unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap(), v);
    assert_eq!(Message::parse(&json!({"id": 5, "cmd": "align", "audio": "a.wav"}).to_string()).unwrap_err().id, Some(5));
    let reply: AlignReply = serde_json::from_value(json!({"words": [{"start": 1.3, "end": 1.6, "conf": 0.9}, null], "model": "mms-fa"})).unwrap();
    assert_eq!(reply.words, vec![Some(AlignedWord { start: 1.3, end: 1.6, conf: 0.9 }), None]);
    assert_eq!(serde_json::to_value(&reply).unwrap()["words"][1], Value::Null);
}

/// `interp` takes one timestep and one output as plain values too, and its
/// defaults (3 channels, float16) are what an absent field means.
#[test]
fn interp_accepts_single_values_and_defaults() {
    let Message::Request(r) = Message::parse(r#"{"id": 1, "cmd": "interp", "width": 4, "height": 2, "aKey": 7, "t": 0.5, "out": "o.bin"}"#).unwrap() else {
        panic!("not a request")
    };
    let Command::Interp(p) = r.command else { panic!("not interp") };
    assert_eq!((p.t.clone(), p.out.clone(), p.channels, p.half, p.ensemble, p.model.clone()), (vec![0.5], vec!["o.bin".to_string()], 3, true, false, None));
    assert_eq!((p.a_key, p.b_key), (Some(7), None));
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Interp(InterpParams { t: vec![0.5], out: vec!["o".into()], ..p.clone() }) })
        .to_line()
        .unwrap();
    assert!(!line.contains("channels") && !line.contains("half"), "{line}");
    let reply: InterpReply = serde_json::from_value(json!({"outputs": [], "miss": true})).unwrap();
    assert!(reply.miss && reply.model.is_empty());
}

/// RIFE 4.22 and 4.25 are the interpolation models (GMFSS Fortuna is gone); 4.25 stays
/// the default.
#[test]
fn rife_is_the_interp_model() {
    assert_eq!(INTERP_MODELS, ["rife4.22", "rife4.25"]);
    assert_eq!(DEFAULT_INTERP_MODEL, "rife4.25");
    assert_eq!(interp_default_files("rife4.25"), ["rife4.25/rife4.25-fp16.onnx"]);
}

/// `upscale`'s defaults (2×, 3 channels, u16 output, float16 model) are what an
/// absent field means, and they stay off the wire.
#[test]
fn upscale_defaults() {
    let Message::Request(r) = Message::parse(r#"{"id": 1, "cmd": "upscale", "width": 4, "height": 2, "input": "i.bin", "out": "o.bin"}"#).unwrap() else {
        panic!("not a request")
    };
    let Command::Upscale(p) = r.command else { panic!("not upscale") };
    assert_eq!((p.factor, p.channels, p.format, p.half, p.model.clone()), (2, 3, FrameFormat::U16, true, None));
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Upscale(p) }).to_line().unwrap();
    assert!(!line.contains("factor") && !line.contains("format") && !line.contains("half"), "{line}");
    let reply: UpscaleReply = serde_json::from_value(json!({"output": "o.bin", "width": 8, "readMs": 1.5})).unwrap();
    assert_eq!((reply.width, reply.read_ms, reply.format), (8, 1.5, FrameFormat::U16));
    assert!(UPSCALE_MODELS.contains(&DEFAULT_UPSCALE_MODEL));
}

/// `restore` takes one model or a list; its defaults (3 channels, u16 output,
/// float16 models, each model's own strength) stay off the wire.
#[test]
fn restore_takes_one_model_or_a_list() {
    let one = r#"{"id": 1, "cmd": "restore", "model": "dehalo", "width": 4, "height": 2, "input": "i.bin", "out": "o.bin"}"#;
    let Message::Request(r) = Message::parse(one).unwrap() else { panic!("not a request") };
    let Command::Restore(p) = r.command else { panic!("not restore") };
    assert_eq!(p.models, ["dehalo"]);
    assert_eq!((p.channels, p.format, p.half, p.strength.len()), (3, FrameFormat::U16, true, 0));
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Restore(p) }).to_line().unwrap();
    assert!(!line.contains("format") && !line.contains("half") && !line.contains("strength"), "{line}");
    let many = r#"{"id": 3, "cmd": "restore", "model": ["scunet", "dehalo"], "width": 4, "height": 2, "input": "i", "out": "o"}"#;
    let Message::Request(r) = Message::parse(many).unwrap() else { panic!("not a request") };
    let Command::Restore(p) = r.command else { panic!("not restore") };
    assert_eq!(p.models, ["scunet", "dehalo"]);
    let reply: RestoreReply = serde_json::from_value(json!({"output": "o", "models": ["dehalo-fp16"], "runMs": 2.0})).unwrap();
    assert_eq!((reply.models.len(), reply.run_ms, reply.format), (1, 2.0, FrameFormat::U16));
    assert!(RESTORE_MODELS.iter().all(|m| !m.is_empty() && m.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'))));
}

/// `segment`'s and `detect`'s defaults stay off the wire; their default models are
/// known ones; replies read with missing fields.
#[test]
fn segment_and_detect_defaults() {
    let line = r#"{"id": 1, "cmd": "segment", "width": 4, "height": 2, "input": "i.bin", "out": "o.bin"}"#;
    let Message::Request(r) = Message::parse(line).unwrap() else { panic!("not a request") };
    let Command::Segment(p) = r.command else { panic!("not segment") };
    assert_eq!(p, SegmentParams { width: 4, height: 2, input: "i.bin".into(), out: "o.bin".into(), ..SegmentParams::default() });
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Segment(p) }).to_line().unwrap();
    for k in ["count", "format", "half", "model"] {
        assert!(!line.contains(k), "{k}: {line}");
    }
    let line = r#"{"id": 1, "cmd": "detect", "width": 4, "height": 2, "input": "i.bin"}"#;
    let Message::Request(r) = Message::parse(line).unwrap() else { panic!("not a request") };
    let Command::Detect(p) = r.command else { panic!("not detect") };
    assert_eq!((p.confidence, p.iou, p.max_detections, p.classes.len(), p.count), (DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_MAX_DETECTIONS, 0, 1));
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Detect(p) }).to_line().unwrap();
    for k in ["confidence", "iou", "maxDetections", "classes", "half", "model", "count"] {
        assert!(!line.contains(k), "{k}: {line}");
    }
    let reply: DetectReply =
        serde_json::from_value(json!({"frames": [[{"class": 2, "score": 0.9, "bbox": [1, 2, 3, 4]}], []], "model": "yolov9-s-fp32"})).unwrap();
    assert_eq!(reply.frames[0][0], Detection { class: 2, score: 0.9, bbox: [1.0, 2.0, 3.0, 4.0] });
    assert!(reply.frames[1].is_empty());
    let reply: SegmentReply = serde_json::from_value(json!({"output": "o", "inputSize": 1024})).unwrap();
    assert_eq!((reply.input_size, reply.format), (1024, FrameFormat::U16));
    assert!(SEGMENT_MODELS.contains(&DEFAULT_SEGMENT_MODEL) && DETECT_MODELS.contains(&DEFAULT_DETECT_MODEL));
    assert_eq!(serde_json::from_value::<SegmentParams>(json!({})).unwrap(), SegmentParams::default());
    assert_eq!(serde_json::from_value::<DetectParams>(json!({})).unwrap(), DetectParams::default());
}

/// A newer worker's model kind doesn't fail the whole `check` reply, and the
/// memory fields of `hello` are optional (an older worker leaves them out).
#[test]
fn unknown_model_kinds_and_missing_memory_fields_are_read() {
    let m = |id: &str, kind: &str| json!({"id": id, "file": "f", "kind": kind, "licence": "l", "size": 1, "present": false, "downloadable": false});
    let reply: CheckReply = serde_json::from_value(json!({"device": "cpu", "models": [m("m", "gguf"), m("n", "onnx")]})).unwrap();
    assert_eq!(reply.models.iter().map(|m| m.kind).collect::<Vec<_>>(), [ModelKind::Other, ModelKind::Onnx]);
    let hello: HelloReply = serde_json::from_value(json!({"protocol": PROTOCOL, "pid": 1, "device": "cpu"})).unwrap();
    assert_eq!((hello.vram_budget, hello.evictions, hello.last_eviction), (None, 0, None));
    let v = serde_json::to_value(HelloReply { vram_budget: Some(9), evictions: 2, last_eviction: Some("x".into()), ..hello }).unwrap();
    assert_eq!((v["vramBudget"].clone(), v["evictions"].clone(), v["lastEviction"].clone()), (json!(9), json!(2), json!("x")));
}

/// Every model command has advice for running out of video memory.
#[test]
fn every_command_has_out_of_memory_advice() {
    for cmd in Command::NAMES {
        assert!(oom_hint(cmd).starts_with("Out of video memory: "), "{cmd}");
    }
    assert!(oom_hint("interp").contains("nearest frame"));
    assert!(oom_hint("upscale").contains("2x"));
}

/// No out-of-memory advice points at the old panel name or at Pixel Motion (a
/// failed AI frame holds the nearest frame and stops a render; it never falls back).
#[test]
fn oom_hints_name_the_ai_engine_and_no_pixel_motion() {
    for cmd in Command::NAMES.iter().copied().chain(["unknown"]) {
        let hint = oom_hint(cmd);
        assert!(!hint.contains("Pixel Motion"), "{cmd}: {hint}");
        assert!(!hint.contains("AI Frames"), "{cmd}: {hint}");
    }
    assert!(oom_hint("interp").contains("Help > AI Add-ons > Details for experts"));
}

/// A queued request's heartbeat carries `queued`; other progress events don't,
/// and an older peer's progress (no `queued`) still reads.
#[test]
fn queued_heartbeats_carry_their_place_in_line() {
    let beat =
        Event::Progress(Progress { id: 3, fraction: -1.0, message: "Waiting".into(), queued: Some(Queued { position: 1, ahead: 1 }), ..Progress::default() });
    assert_eq!(
        serde_json::to_value(&beat).unwrap(),
        json!({"event": "progress", "id": 3, "fraction": -1.0, "message": "Waiting", "queued": {"position": 1, "ahead": 1}})
    );
    let plain = Event::Progress(Progress { id: 3, fraction: 0.5, ..Progress::default() });
    assert!(serde_json::to_value(&plain).unwrap().get("queued").is_none());
    assert_eq!(Event::parse(r#"{"event":"progress","id":3,"fraction":0.5}"#), plain);
}

/// A request's `sched` goes out and comes back; the classes spell lowercase.
#[test]
fn a_request_with_sched_round_trips() {
    let r = Request { id: 3, sched: Some(Sched { class: Class::Viewer, rank: 0, editor_cap: None }), command: Command::Hello(HelloParams::default()) };
    let line = Message::Request(r.clone()).to_line().unwrap();
    let v: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["sched"], json!({"class": "viewer", "rank": 0}), "{line}");
    assert_eq!(round_trip(&Message::Request(r.clone())), Message::Request(r));
    for (class, word) in [(Class::Export, "export"), (Class::User, "user"), (Class::Prefetch, "prefetch")] {
        assert_eq!(serde_json::to_value(class).unwrap(), json!(word));
    }
    // A request without one sends none.
    let plain = Message::Request(Request::new(4, Command::Hello(HelloParams::default()))).to_line().unwrap();
    assert!(!plain.contains("sched"), "{plain}");
    // A class this side doesn't know reads as `Unknown` (the worker treats it as `user`).
    let Message::Request(r) = Message::parse(r#"{"id":5,"cmd":"hello","sched":{"class":"realtime","rank":2}}"#).unwrap() else { panic!() };
    assert_eq!(r.sched, Some(Sched { class: Class::Unknown, rank: 2, editor_cap: None }));
}

/// Unknown top-level fields are ignored (the compatibility rule).
#[test]
fn an_unknown_top_level_field_still_parses() {
    let Message::Request(r) = Message::parse(r#"{"id":1,"cmd":"hello","future":3}"#).unwrap() else { panic!() };
    assert_eq!(r, Request::new(1, Command::Hello(HelloParams::default())));
}

/// A malformed `sched` reads as none: the request still runs.
#[test]
fn a_bad_sched_reads_as_none() {
    for bad in [r#""sched":5"#, r#""sched":"viewer""#, r#""sched":{"class":7}"#, r#""sched":{"class":"viewer","rank":-1}"#, r#""sched":null"#] {
        let line = format!(r#"{{"id":1,"cmd":"hello",{bad}}}"#);
        let Message::Request(r) = Message::parse(&line).unwrap_or_else(|e| panic!("{line}: {e}")) else { panic!() };
        assert_eq!(r.sched, None, "{line}");
        assert_eq!(r.command, Command::Hello(HelloParams::default()));
    }
    // An older worker's `hello` (no `scheduler`) reads as false.
    let h: HelloReply = serde_json::from_value(json!({"protocol": 1, "pid": 2, "device": "cpu"})).unwrap();
    assert!(!h.scheduler);
}

/// `sched` is the envelope's: the command parses the same with or without it.
#[test]
fn sched_never_reaches_the_command() {
    let plain = r#"{"id":2,"cmd":"cuts","input":"f.bin","width":64,"height":36,"count":2}"#;
    let ranked = r#"{"id":2,"cmd":"cuts","input":"f.bin","width":64,"height":36,"count":2,"sched":{"class":"prefetch","rank":9}}"#;
    let (Message::Request(a), Message::Request(b)) = (Message::parse(plain).unwrap(), Message::parse(ranked).unwrap()) else { panic!() };
    assert_eq!(a.command, b.command);
    assert!(matches!(a.command, Command::Cuts(_)));
    assert_eq!((a.sched, b.sched), (None, Some(Sched { class: Class::Prefetch, rank: 9, editor_cap: None })));
}

/// `manual` is optional in `check`'s models (an older worker leaves it out) and
/// round trips.
#[test]
fn manual_models_are_optional() {
    let old: ModelStatus =
        serde_json::from_value(json!({"id": "m", "file": "f", "kind": "onnx", "licence": "l", "size": 1, "present": false, "downloadable": false})).unwrap();
    assert!(!old.manual);
    let v = serde_json::to_value(ModelStatus { manual: true, ..old }).unwrap();
    assert_eq!(v["manual"], json!(true));
}

/// `queue` takes no parameters, round trips as a request, and its reply keeps the
/// waiting order and spells camelCase; an old worker's reply without `waiting` reads as empty.
#[test]
fn the_queue_command_and_its_reply_round_trip() {
    let m = Message::Request(Request::new(7, Command::Queue(QueueParams {})));
    assert_eq!(round_trip(&m), m);
    let v: Value = serde_json::from_str(&m.to_line().unwrap()).unwrap();
    assert_eq!(v, json!({"id": 7, "cmd": "queue"}));
    assert!(Command::NAMES.contains(&"queue"));
    let reply = QueueReply {
        running: Some(QueueEntry {
            id: 4,
            cmd: "recognise".into(),
            class: Class::User,
            rank: 0,
            waited_ms: 0,
            elapsed_ms: Some(12_500),
            fraction: Some(0.25),
            message: Some("Transcribing".into()),
        }),
        waiting: vec![
            QueueEntry { id: 9, cmd: "interp".into(), class: Class::Viewer, rank: 0, waited_ms: 300, ..QueueEntry::default() },
            QueueEntry { id: 6, cmd: "recognise".into(), class: Class::User, rank: 0, waited_ms: 9_000, ..QueueEntry::default() },
        ],
        outer: None,
    };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!(v["running"]["elapsedMs"], json!(12_500));
    assert_eq!(v["running"]["class"], json!("user"));
    assert_eq!(v["waiting"][0]["waitedMs"], json!(300));
    assert_eq!(v["waiting"][0]["class"], json!("viewer"));
    assert!(v["waiting"][0].get("elapsedMs").is_none() && v["waiting"][0].get("fraction").is_none(), "{v}");
    let back: QueueReply = serde_json::from_value(v).unwrap();
    assert_eq!(back, reply);
    assert_eq!(back.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [9, 6], "the order is kept");
    let idle: QueueReply = serde_json::from_value(json!({})).unwrap();
    assert_eq!(idle, QueueReply::default());
    assert!(serde_json::to_value(&reply).unwrap().get("outer").is_none(), "no paused job: no key");
}

/// A job paused at a checkpoint comes back as `outer` (the nested one is
/// `running`); a reply without it (an older worker) reads as none.
#[test]
fn the_queue_reply_names_the_paused_job() {
    let reply = QueueReply {
        running: Some(QueueEntry { id: 9, cmd: "upscale".into(), class: Class::Viewer, elapsed_ms: Some(40), ..QueueEntry::default() }),
        waiting: vec![],
        outer: Some(QueueEntry { id: 4, cmd: "speak".into(), class: Class::User, elapsed_ms: Some(9_000), fraction: Some(0.5), ..QueueEntry::default() }),
    };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!((v["outer"]["id"].clone(), v["outer"]["cmd"].clone(), v["outer"]["elapsedMs"].clone()), (json!(4), json!("speak"), json!(9_000)));
    let back: QueueReply = serde_json::from_value(v).unwrap();
    assert_eq!(back, reply);
    let old: QueueReply = serde_json::from_value(json!({"running": {"id": 9, "cmd": "upscale", "class": "viewer", "rank": 0, "waitedMs": 0}})).unwrap();
    assert_eq!(old.outer, None);
}

/// Every command has a family; only frame models are `Vision`.
#[test]
fn commands_name_their_family() {
    let line = |l: &str| match Message::parse(l).unwrap() {
        Message::Request(r) => r.command,
        other => panic!("{other:?}"),
    };
    assert_eq!(line(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#).family(), Family::Speech);
    assert_eq!(line(r#"{"id":1,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#).family(), Family::Vision);
    assert_eq!(line(r#"{"id":1,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#).family(), Family::Analysis);
    assert_eq!(line(r#"{"id":1,"cmd":"hello"}"#).family(), Family::Control);
}

/// `memory` takes no parameters and is a control command; its reply spells
/// camelCase, leaves the memory figures out off the GPU, and an empty reply (an older peer's
/// missing fields) reads as the default.
#[test]
fn the_memory_command_and_its_reply_round_trip() {
    let m = Message::Request(Request::new(3, Command::Memory(MemoryParams {})));
    assert_eq!(round_trip(&m), m);
    let v: Value = serde_json::from_str(&m.to_line().unwrap()).unwrap();
    assert_eq!(v, json!({"id": 3, "cmd": "memory"}));
    assert!(Command::NAMES.contains(&"memory"));
    assert_eq!(Command::Memory(MemoryParams {}).family(), Family::Control);
    let reply = MemoryReply {
        budget: Some(13_600_000_000),
        reserve: Some(2_400_000_000),
        free: Some(9_000_000_000),
        total: Some(16_000_000_000),
        loaded: vec![MemoryModel { id: "rife4.25-fp16".into(), cost: 3_100_000_000 }],
        costs: vec![MemoryCost {
            id: "rife4.25-fp16".into(),
            weights: 40_000_000,
            load_ms: 700,
            resident: 0,
            peaks: vec![MemoryPeak { bucket: "1080p".into(), bytes: 3_000_000_000, run_ms: 31, runs: 5, level: 0 }],
        }],
        costs_file: Some("C:/x/ml-costs.json".into()),
        ..MemoryReply::default()
    };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!(v["costs"][0]["loadMs"], json!(700));
    assert_eq!(v["costs"][0]["peaks"][0], json!({"bucket": "1080p", "bytes": 3_000_000_000u64, "runMs": 31, "runs": 5}));
    assert_eq!(v["costsFile"], json!("C:/x/ml-costs.json"));
    let back: MemoryReply = serde_json::from_value(v).unwrap();
    assert_eq!(back, reply);
    let cpu = serde_json::to_value(MemoryReply::default()).unwrap();
    assert_eq!(cpu, json!({"loaded": [], "costs": []}));
    assert_eq!(serde_json::from_value::<MemoryReply>(json!({})).unwrap(), MemoryReply::default());
}

/// `hello`'s reserve, its reason and the overcommit warning are optional: they
/// spell camelCase, are left out when absent, and an older worker's `hello` without them parses.
#[test]
fn hello_carries_the_reserve_and_the_spill_warning() {
    let old: HelloReply = serde_json::from_value(json!({"protocol": 1, "pid": 2, "device": "cuda:x", "vramBudget": 9})).unwrap();
    assert_eq!((old.reserve, old.reserve_why.as_deref(), old.spill.as_deref()), (None, None, None));
    let v = serde_json::to_value(&old).unwrap();
    assert!(v.get("reserve").is_none() && v.get("reserveWhy").is_none() && v.get("spill").is_none(), "{v}");
    let hello = HelloReply {
        reserve: Some(3_400_000_000),
        reserve_why: Some("editor peak 3.1 GB".into()),
        spill: Some("GPU memory is overcommitted: depth-v2-small ran 7.2× slower".into()),
        ..old
    };
    let v = serde_json::to_value(&hello).unwrap();
    assert_eq!(v["reserve"], json!(3_400_000_000u64));
    assert_eq!(v["reserveWhy"], json!("editor peak 3.1 GB"));
    assert!(v["spill"].as_str().is_some_and(|s| s.contains("7.2×")));
    assert_eq!(serde_json::from_value::<HelloReply>(v).unwrap(), hello);
}

/// `memory`'s retry, spill and reserve fields round-trip, a peak's level is left out
/// at 0, and a reply from before them reads with their defaults.
#[test]
fn the_memory_reply_carries_retries_spill_and_the_reserves_reason() {
    let reply = MemoryReply {
        reserve: Some(3_400_000_000),
        reserve_why: Some("editor peak 3.1 GB".into()),
        spill: Some("GPU memory is overcommitted: rife ran 6.0× slower".into()),
        others_peak: Some(3_100_000_000),
        oom_retries: 2,
        last_oom_retry: Some(OomRetry { cmd: "upscale".into(), level: 2, detail: "512 px tiles".into(), ok: true, ago_secs: 120 }),
        costs: vec![MemoryCost {
            id: "compact-fp16".into(),
            peaks: vec![
                MemoryPeak { bucket: "2160p".into(), bytes: 1, run_ms: 2, runs: 3, level: 2 },
                MemoryPeak { bucket: "1080p".into(), bytes: 1, run_ms: 2, runs: 3, level: 0 },
            ],
            ..MemoryCost::default()
        }],
        ..MemoryReply::default()
    };
    let v = serde_json::to_value(&reply).unwrap();
    assert_eq!(v["reserveWhy"], json!("editor peak 3.1 GB"));
    assert_eq!(v["othersPeak"], json!(3_100_000_000u64));
    assert_eq!(v["oomRetries"], json!(2));
    assert_eq!(v["lastOomRetry"], json!({"cmd": "upscale", "level": 2, "detail": "512 px tiles", "ok": true, "agoSecs": 120}));
    assert_eq!(v["costs"][0]["peaks"][0]["level"], json!(2));
    assert!(v["costs"][0]["peaks"][1].get("level").is_none(), "level 0 is left out");
    assert_eq!(serde_json::from_value::<MemoryReply>(v).unwrap(), reply);
    let old: MemoryReply = serde_json::from_value(json!({"reserve": 5, "loaded": [], "costs": [{"id": "a", "peaks": [{"bucket": "720p"}]}]})).unwrap();
    assert_eq!((old.reserve_why, old.spill, old.others_peak, old.oom_retries, old.last_oom_retry), (None, None, None, 0, None));
    assert_eq!(old.costs[0].peaks[0].level, 0);
}

/// `pin`, `unpin` and `preload` spell as documented, are known command names (pins
/// answer at once like `hello`, `preload` loads), `unload.force` is left out when false, and
/// `hello` / `memory` carry `pins` only when there are some (an older worker's replies parse).
#[test]
fn pins_and_preload_spell_as_documented() {
    let line = |c: Command| -> Value { serde_json::from_str(&Message::Request(Request::new(2, c)).to_line().unwrap()).unwrap() };
    assert_eq!(
        line(Command::Pin(PinParams { models: vec!["mms-fa".into()], reason: "Auto Captions".into() })),
        json!({"id": 2, "cmd": "pin", "models": ["mms-fa"], "reason": "Auto Captions"})
    );
    assert_eq!(line(Command::Unpin(UnpinParams { models: None, reason: Some("AI frames".into()) })), json!({"id": 2, "cmd": "unpin", "reason": "AI frames"}));
    assert_eq!(line(Command::Unpin(UnpinParams::default())), json!({"id": 2, "cmd": "unpin"}));
    assert_eq!(line(Command::Preload(PreloadParams { models: vec!["a".into()] })), json!({"id": 2, "cmd": "preload", "models": ["a"]}));
    assert_eq!(line(Command::Unload(UnloadParams { models: None, force: false })), json!({"id": 2, "cmd": "unload"}));
    assert_eq!(line(Command::Unload(UnloadParams { models: None, force: true })), json!({"id": 2, "cmd": "unload", "force": true}));
    for name in ["pin", "unpin", "preload"] {
        assert!(Command::NAMES.contains(&name), "{name}");
    }
    assert_eq!(Command::Preload(PreloadParams::default()).family(), Family::Control);
    let old: HelloReply = serde_json::from_value(json!({"protocol": 1, "pid": 2, "device": "cpu"})).unwrap();
    assert!(old.pins.is_empty());
    assert!(serde_json::to_value(&old).unwrap().get("pins").is_none(), "no pins: left out");
    let pins = vec![PinEntry { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Speech Studio".into()] }];
    let h = HelloReply { pins: pins.clone(), ..old };
    let v = serde_json::to_value(&h).unwrap();
    assert_eq!(v["pins"], json!([{"model": "qwen3-tts-1.7b-base", "reasons": ["Speech Studio"]}]));
    assert_eq!(serde_json::from_value::<HelloReply>(v).unwrap(), h);
    let m = MemoryReply { pins, ..MemoryReply::default() };
    assert_eq!(serde_json::from_value::<MemoryReply>(serde_json::to_value(&m).unwrap()).unwrap(), m);
    let reply = PreloadReply { loaded: vec!["a".into()], already: vec![], failed: vec![ModelError { id: "b".into(), error: "no room".into() }] };
    assert_eq!(serde_json::to_value(&reply).unwrap(), json!({"loaded": ["a"], "already": [], "failed": [{"id": "b", "error": "no room"}]}));
    let refused: PinReply = serde_json::from_value(json!({"pinned": [], "refused": [{"id": "rife4.25-fp16", "error": "over half the budget"}]})).unwrap();
    assert_eq!(refused.refused[0].id, "rife4.25-fp16");
}

/// `wordTimes` is optional: absent it parses as `None` and isn't written; the two
/// values are `dtw` and `segment`.
#[test]
fn word_times_are_optional() {
    let parse = |v: serde_json::Value| match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    let p = parse(json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}));
    assert_eq!(p.word_times, None);
    let line = Message::Request(Request { sched: None, id: 1, command: Command::Recognise(p.clone()) }).to_line().unwrap();
    assert!(!line.contains("wordTimes"), "{line}");
    assert_eq!(parse(json!({"id": 2, "cmd": "recognise", "audio": "clip.wav", "wordTimes": "segment"})).word_times, Some(WordTimes::Segment));
    assert_eq!(parse(json!({"id": 3, "cmd": "recognise", "audio": "clip.wav", "wordTimes": "dtw"})).word_times, Some(WordTimes::Dtw));
    let seg = RecogniseParams { word_times: Some(WordTimes::Segment), ..p };
    let line = Message::Request(Request { sched: None, id: 4, command: Command::Recognise(seg) }).to_line().unwrap();
    assert!(line.contains(r#""wordTimes":"segment""#), "{line}");
    assert!(Message::parse(&json!({"id": 5, "cmd": "recognise", "audio": "clip.wav", "wordTimes": "words"}).to_string()).is_err());
}

/// `quality` and `vadModel` are optional (absent: not written) and take their wire
/// names; `Quality::resolve` picks Accurate on CUDA and Fast on the CPU when none is asked for.
#[test]
fn quality_and_vad_model_are_optional() {
    let parse = |v: serde_json::Value| match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    let p = parse(json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}));
    assert_eq!((p.quality, p.vad_model), (None, None));
    let line = Message::Request(Request { sched: None, id: 1, command: Command::Recognise(p.clone()) }).to_line().unwrap();
    assert!(!line.contains("quality") && !line.contains("vadModel"), "{line}");
    let q = parse(json!({"id": 2, "cmd": "recognise", "audio": "clip.wav", "quality": "accurate", "vadModel": "energy"}));
    assert_eq!((q.quality, q.vad_model), (Some(Quality::Accurate), Some(VadModel::Energy)));
    assert!(Message::parse(&json!({"id": 3, "cmd": "recognise", "audio": "clip.wav", "quality": "best"}).to_string()).is_err());
    assert_eq!(Quality::resolve(None, true), Quality::Accurate);
    assert_eq!(Quality::resolve(None, false), Quality::Fast);
    assert_eq!(Quality::resolve(Some(Quality::Fast), true), Quality::Fast);
    assert_eq!((Quality::parse(" Accurate "), Quality::parse("x")), (Some(Quality::Accurate), None));
    assert_eq!(Quality::Fast.name(), "fast");
}

/// `task` is optional (absent: not written, Transcribe) and takes its wire names.
#[test]
fn the_task_is_optional() {
    let parse = |v: serde_json::Value| match Message::parse(&v.to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    let p = parse(json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}));
    assert_eq!(p.task, None);
    let line = Message::Request(Request { sched: None, id: 1, command: Command::Recognise(p.clone()) }).to_line().unwrap();
    assert!(!line.contains("task"), "{line}");
    assert_eq!(parse(json!({"id": 2, "cmd": "recognise", "audio": "clip.wav", "task": "translate"})).task, Some(Task::Translate));
    assert_eq!(parse(json!({"id": 3, "cmd": "recognise", "audio": "clip.wav", "task": "transcribe"})).task, Some(Task::Transcribe));
    let t = RecogniseParams { task: Some(Task::Translate), ..p };
    let line = Message::Request(Request { sched: None, id: 4, command: Command::Recognise(t) }).to_line().unwrap();
    assert!(line.contains(r#""task":"translate""#), "{line}");
    assert!(Message::parse(&json!({"id": 5, "cmd": "recognise", "audio": "clip.wav", "task": "dub"}).to_string()).is_err());
}

#[test]
fn speaker_embed_takes_an_audio_reference_and_spans() {
    let Message::Request(Request { command: Command::SpeakerEmbed(p), .. }) =
        Message::parse(&json!({"id": 1, "cmd": "speakerEmbed", "audio": {"path": "a.wav", "start": 2.0}, "spans": [[0.0, 1.5], [3.0, 4.0]]}).to_string())
            .unwrap()
    else {
        panic!()
    };
    assert_eq!(p.audio.span(), (Some(2.0), None));
    assert_eq!(p.spans, vec![[0.0, 1.5], [3.0, 4.0]]);
    assert_eq!(Command::SpeakerEmbed(p.clone()).family(), Family::Speech);
    let v: Value = serde_json::from_str(&Message::Request(Request { sched: None, id: 1, command: Command::SpeakerEmbed(p) }).to_line().unwrap()).unwrap();
    assert_eq!(v["cmd"], json!("speakerEmbed"));
    // No spans field: a bad request that keeps the id.
    let e = Message::parse(&json!({"id": 4, "cmd": "speakerEmbed", "audio": "a.wav"}).to_string()).unwrap_err();
    assert_eq!(e.id, Some(4));
    let r: SpeakerEmbedReply = serde_json::from_value(json!({"embeddings": [[0.5, -0.5]]})).unwrap();
    assert_eq!(r.embeddings, vec![vec![0.5, -0.5]]);
    assert!(oom_hint("speakerEmbed").contains("speech model"));
}

#[test]
fn separate_takes_optional_mode_and_limit() {
    // An old host's request: no mode, no limit.
    let Message::Request(Request { command: Command::Separate(p), .. }) =
        Message::parse(&json!({"id": 2, "cmd": "separate", "input": "in.wav", "output": "out.wav", "model": "dfn3"}).to_string()).unwrap()
    else {
        panic!()
    };
    assert_eq!((p.input.as_str(), p.output.as_str(), p.model.as_str(), p.mode.clone(), p.atten_limit_db), ("in.wav", "out.wav", "dfn3", None, None));
    assert_eq!(Command::Separate(p.clone()).family(), Family::Speech);
    let v: Value = serde_json::from_str(&Message::Request(Request { sched: None, id: 2, command: Command::Separate(p) }).to_line().unwrap()).unwrap();
    assert_eq!(v, json!({"id": 2, "cmd": "separate", "input": "in.wav", "output": "out.wav", "model": "dfn3"}));
    let Message::Request(Request { command: Command::Separate(p), .. }) =
        Message::parse(&json!({"id": 3, "cmd": "separate", "input": "a", "output": "b", "model": "dfn3", "mode": "fast", "attenLimitDb": 12.0}).to_string())
            .unwrap()
    else {
        panic!()
    };
    assert_eq!((p.mode.as_deref(), p.atten_limit_db), (Some("fast"), Some(12.0)));
    let r: SeparateReply = serde_json::from_value(json!({"output": "b", "seconds": 1.5, "rate": 44100, "model": "dfn3"})).unwrap();
    assert_eq!((r.rate, r.seconds), (44_100, 1.5));
    assert!(SEPARATE_MODELS.contains(&"dfn3"));
    // Best's separator; an older host's `dfn3` request is unchanged.
    assert_eq!(SEPARATE_MODELS, ["dfn3", "htdemucs"]);
}

/// The kernel facts travel flat in `ready` and `hello`; an older worker's lines
/// (without them) still read, and an older host ignores them.
#[test]
fn kernel_facts_are_flat_optional_fields_of_ready_and_hello() {
    let kernels = GpuKernels {
        compute_cap: Some("7.5".into()),
        kernel_arch: Some("sm_120a".into()),
        bf16: Some(false),
        kernel_probe: Some(KernelProbe::fail(ProbeKind::Arch, "kernels not built for this GPU")),
        gpu_uuid: Some("GPU-00112233-4455-6677-8899-aabbccddeeff".into()),
        pci_bus_id: Some("0000:03:00".into()),
        gpu_name: Some("NVIDIA GeForce RTX 2080 Ti".into()),
    };
    let ready = Event::Ready(Ready { pid: 7, protocol: PROTOCOL, kernels: kernels.clone() });
    let v = serde_json::to_value(&ready).unwrap();
    assert_eq!(v["computeCap"], json!("7.5"));
    assert_eq!(v["kernelProbe"], json!({"pass": false, "kind": "arch", "reason": "kernels not built for this GPU"}));
    assert_eq!(Event::parse(&v.to_string()), ready, "round trip through the tagged event");
    let old = Event::parse(r#"{"event": "ready", "pid": 3, "protocol": 1}"#);
    assert_eq!(old, Event::Ready(Ready { pid: 3, protocol: 1, ..Ready::default() }));
    let hello = HelloReply { protocol: PROTOCOL, device: "cpu".into(), kernels: kernels.clone(), ..HelloReply::default() };
    let hv = serde_json::to_value(&hello).unwrap();
    assert_eq!((hv["kernelArch"].clone(), hv["bf16"].clone(), hv["gpuUuid"].clone()), (json!("sm_120a"), json!(false), json!(kernels.gpu_uuid)));
    assert_eq!(serde_json::from_value::<HelloReply>(hv).unwrap(), hello);
    let bare = serde_json::to_value(HelloReply::default()).unwrap();
    assert!(bare.get("computeCap").is_none() && bare.get("kernelProbe").is_none(), "{bare}");
}

/// Which PTX target loads on which card (cudaforge's targets: plain, `a`, `f`).
#[test]
fn kernel_targets_fit_their_cards() {
    use crate::kernels::kernel_arch_fits as fits;
    assert!(fits((12, 0), "sm_120a"), "the main worker on the 5060 Ti");
    assert!(!fits((7, 5), "sm_120a"), "the main worker on Turing");
    assert!(!fits((12, 1), "sm_120a"), "arch-specific PTX is not forward compatible");
    assert!(!fits((8, 9), "sm_120a"));
    assert!(fits((7, 5), "sm_75") && fits((8, 6), "sm_75") && fits((12, 0), "sm_75"), "plain PTX JITs forward");
    assert!(!fits((6, 1), "sm_75"), "a Pascal card is older than the PTX");
    assert!(fits((12, 1), "sm_121f") && fits((12, 3), "sm_121f") && !fits((12, 0), "sm_121f") && !fits((13, 0), "sm_121f"));
    assert!(fits((8, 0), "compute_80") && fits((9, 0), "SM_80"));
    assert!(!fits((12, 0), "") && !fits((12, 0), "sm_") && !fits((12, 0), "sm_120x") && !fits((12, 0), "garbage"));
    assert_eq!(crate::kernels::parse_compute_cap("7.5"), Some((7, 5)));
    assert_eq!(crate::kernels::parse_compute_cap(" 12.0 "), Some((12, 0)));
    assert_eq!(crate::kernels::parse_compute_cap("75"), None);
}

/// The PTX's `.target` line names the arch the worker's kernels were built for.
#[test]
fn the_kernel_arch_is_read_from_the_ptx_target() {
    use crate::kernels::ptx_target;
    let ptx = "//\n// Generated by NVIDIA NVVM Compiler\n.version 9.1\n.target sm_120a\n.address_size 64\n";
    assert_eq!(ptx_target(ptx).as_deref(), Some("sm_120a"));
    assert_eq!(ptx_target(".version 8.0\n  .target sm_75, debug\n").as_deref(), Some("sm_75"));
    assert_eq!(ptx_target(".version 8.0\n"), None);
    assert_eq!(ptx_target(".target \n"), None);
    let uuid = crate::kernels::gpu_uuid(&[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);
    assert_eq!(uuid, "GPU-00112233-4455-6677-8899-aabbccddeeff");
}

/// The self-test's verdicts. The kind only words the message; a misfit card is an
/// arch failure whatever code the driver gave.
#[test]
fn a_missing_kernel_is_said_plainly() {
    use crate::kernels::missing_kernel_hint as hint;
    let raw = "DriverError(CUDA_ERROR_NOT_FOUND, \"named symbol not found\")";
    let turing = GpuKernels { compute_cap: Some("7.5".into()), kernel_arch: Some("sm_75".into()), bf16: Some(false), ..GpuKernels::default() };
    let h = hint(raw, &turing).unwrap();
    // No model runs in bf16 on such a card any more (Whisper f16, Qwen3-TTS
    // f32): the hint names the build and the card, not bf16.
    assert!(
        h.starts_with("a GPU kernel this model needs isn't in this ML worker build (sm_75) for this GPU (compute 7.5)") && h.ends_with(&format!("({raw})")),
        "{h}"
    );
    assert!(!h.contains("bf16"), "{h}");
    let other = GpuKernels { bf16: Some(true), kernel_arch: Some("sm_120a".into()), ..turing.clone() };
    assert!(hint(raw, &other).unwrap().starts_with("a GPU kernel this model needs isn't in this ML worker build (sm_120a)"));
    assert_eq!(hint("loading model.safetensors: no such file", &turing), None);
    assert_eq!(hint("CUDA_ERROR_OUT_OF_MEMORY", &turing), None);
}

#[test]
fn the_kernel_self_test_sorts_its_failures() {
    use crate::kernels::{cu, judge, probe_kind};
    assert_eq!(judge(None, Some((7, 5)), Some("sm_75")), KernelProbe::pass());
    let arch = judge(Some(("DriverError(CUDA_ERROR_INVALID_PTX)", Some(cu::INVALID_PTX))), Some((7, 5)), Some("sm_120a"));
    assert_eq!(arch.kind, Some(ProbeKind::Arch));
    assert!(arch.reason.as_deref().is_some_and(|r| r.starts_with("kernels not built for this GPU (compute 7.5; this worker has sm_120a)")), "{arch:?}");
    // A misfit card with an odd code (the driver said out of memory) is still an arch failure.
    assert_eq!(judge(Some(("oom", Some(cu::OUT_OF_MEMORY))), Some((7, 5)), Some("sm_120a")).kind, Some(ProbeKind::Arch));
    // An old driver on a card the PTX fits: "update the driver".
    let drv = judge(Some(("ptx", Some(cu::UNSUPPORTED_PTX_VERSION))), Some((7, 5)), Some("sm_75"));
    assert_eq!(drv.kind, Some(ProbeKind::Driver));
    assert!(drv.reason.as_deref().is_some_and(|r| r.starts_with("update the NVIDIA driver")), "{drv:?}");
    for c in [cu::JIT_COMPILER_NOT_FOUND, cu::JIT_COMPILATION_DISABLED, cu::INSUFFICIENT_DRIVER, cu::SYSTEM_DRIVER_MISMATCH] {
        assert_eq!(probe_kind(Some(c)), ProbeKind::Driver, "{c}");
    }
    for c in [cu::INVALID_PTX, cu::NO_BINARY_FOR_GPU, cu::INVALID_IMAGE, cu::NOT_FOUND] {
        assert_eq!(probe_kind(Some(c)), ProbeKind::Arch, "{c}");
    }
    assert_eq!(probe_kind(Some(cu::OUT_OF_MEMORY)), ProbeKind::Other);
    assert_eq!(probe_kind(None), ProbeKind::Other);
    // A fitting card where loading failed anyway (a corrupt JIT cache): the code words it.
    assert_eq!(judge(Some(("img", Some(cu::INVALID_IMAGE))), Some((12, 0)), Some("sm_120a")).kind, Some(ProbeKind::Arch));
    let other = judge(Some(("cublas", None)), None, None);
    assert_eq!(other.kind, Some(ProbeKind::Other));
    assert!(other.reason.as_deref().is_some_and(|r| r.contains("compute capability unknown")), "{other:?}");
}

/// `check`'s SHA-256 and frame-weights flag are optional on the wire (an older
/// worker leaves them out) and absent again when empty.
#[test]
fn model_status_sha256_and_frame_weights_are_optional() {
    let old: ModelStatus =
        serde_json::from_value(json!({"id": "m", "file": "f", "kind": "onnx", "licence": "l", "size": 1, "present": false, "downloadable": false})).unwrap();
    assert!(old.sha256.is_empty() && !old.frame_weights);
    let v = serde_json::to_value(&old).unwrap();
    assert!(v.get("sha256").is_none() && v.get("frameWeights").is_none());
    let v = serde_json::to_value(ModelStatus { sha256: "ab".into(), frame_weights: true, ..old }).unwrap();
    assert_eq!((v["sha256"].as_str(), v["frameWeights"].as_bool()), (Some("ab"), Some(true)));
}

/// A recognition or enhancement that isn't split sends and answers what it did
/// before (no `split`, `chunks`, `chunk`, `pieces`, `regions`, `nOut`); a split's fields round-trip.
#[test]
fn split_fields_are_absent_unless_split() {
    let p = match Message::parse(&json!({"id": 1, "cmd": "recognise", "audio": "clip.wav"}).to_string()).unwrap() {
        Message::Request(Request { command: Command::Recognise(p), .. }) => p,
        other => panic!("{other:?}"),
    };
    assert_eq!(p.split, None);
    let v = serde_json::to_value(&p).unwrap();
    assert!(v.get("split").is_none(), "{v}");
    let r = serde_json::to_value(RecogniseReply::default()).unwrap();
    assert!(r.get("pieces").is_none() && r.get("regions").is_none(), "{r}");
    let split = RecogniseSplit { plan: false, regions: vec![[16_000, 48_000]], share: Some([3, 7]), precision: Some("f16".into()) };
    let with = RecogniseParams { split: Some(split.clone()), ..p };
    let v = serde_json::to_value(&with).unwrap();
    assert_eq!(v["split"], json!({"regions": [[16000, 48000]], "share": [3, 7], "precision": "f16"}));
    assert_eq!(serde_json::from_value::<RecogniseParams>(v).unwrap().split, Some(split));
    let e: EnhanceParams = serde_json::from_value(json!({"input": "a.wav", "output": "b.wav"})).unwrap();
    assert_eq!((e.chunks, e.chunk), (None, None));
    let ev = serde_json::to_value(&e).unwrap();
    assert!(ev.get("chunks").is_none() && ev.get("chunk").is_none(), "{ev}");
    let er = serde_json::to_value(EnhanceReply::default()).unwrap();
    assert!(er.get("nOut").is_none() && er.get("chunkCount").is_none(), "{er}");
}

/// The offered lists are the worker's lists without the retired models, in their
/// order; the lists only grow at the end; the default upscaler is offered.
#[test]
fn offered_models_are_the_known_ones_less_the_retired() {
    let offered = |all: &[&'static str], retired: &[&str]| all.iter().copied().filter(|m| !retired.contains(m)).collect::<Vec<_>>();
    assert_eq!(offered(UPSCALE_MODELS, RETIRED_UPSCALE_MODELS), OFFERED_UPSCALE_MODELS);
    // The restore list is the same set, the offered order append-only (HurrDeblur last: the popup stores indices).
    let mut by_name = offered(RESTORE_MODELS, RETIRED_RESTORE_MODELS);
    by_name.sort_unstable();
    let mut want = OFFERED_RESTORE_MODELS.to_vec();
    want.sort_unstable();
    assert_eq!(by_name, want);
    assert_eq!(&OFFERED_RESTORE_MODELS[..5], ["scunet", "deh264_real", "deh264_span", "dehalo", "restormer_defocus"], "append only");
    assert_eq!(OFFERED_RESTORE_MODELS.last(), Some(&"hurrdeblur"));
    assert!(!retired_model("hurrdeblur"));
    assert!(RETIRED_UPSCALE_MODELS.iter().all(|m| UPSCALE_MODELS.contains(m)));
    assert!(RETIRED_RESTORE_MODELS.iter().all(|m| RESTORE_MODELS.contains(m)));
    assert_eq!(&UPSCALE_MODELS[..5], ["compact", "span", "cugan", "rtmosr", "animesr"], "append only");
    assert_eq!(RESTORE_MODELS[10], "dehalo", "append only");
    assert!(OFFERED_UPSCALE_MODELS.contains(&DEFAULT_UPSCALE_MODEL));
    assert!(retired_model("nafnet") && retired_model("animesr") && !retired_model("scunet") && !retired_model("compact"));
    assert!(UPSCALE_MODELS.iter().all(|m| !m.is_empty() && m.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'))));
}
