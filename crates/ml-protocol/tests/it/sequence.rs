//! `upscale`'s sequence (a temporal upscaler's carried state): absent by default and
//! off the wire, its fields round-trip, an old request without it still parses, and the reply's
//! replay count is off the wire at 0.

use effectcraft_ml_protocol::{Command, Message, OFFERED_UPSCALE_MODELS, Request, UPSCALE_MODELS, UpscaleParams, UpscaleReply, UpscaleSequence, retired_model};

fn upscale_of(line: &str) -> UpscaleParams {
    match Message::parse(line) {
        Ok(Message::Request(Request { command: Command::Upscale(p), .. })) => p,
        other => panic!("not an upscale request: {other:?}"),
    }
}

#[test]
fn the_sequence_is_optional_and_round_trips() {
    let old = upscale_of(r#"{"id": 1, "cmd": "upscale", "model": "realviformer", "width": 4, "height": 2, "input": "i.bin", "out": "o.bin"}"#);
    assert_eq!(old.sequence, None, "a request without one is the frame alone");
    let line = Message::Request(Request { sched: None, id: 1, command: Command::Upscale(old.clone()) }).to_line().unwrap();
    assert!(!line.contains("sequence"), "{line}");

    let seq = UpscaleSequence { key: "fx1.0".into(), after: u64::MAX, tag: 7, history: vec!["h0.bin".into(), "h1.bin".into()] };
    let p = UpscaleParams { sequence: Some(seq.clone()), ..old };
    let line = Message::Request(Request { sched: None, id: 2, command: Command::Upscale(p.clone()) }).to_line().unwrap();
    assert!(line.contains(r#""sequence":{"key":"fx1.0","after":18446744073709551615,"tag":7,"history":["h0.bin","h1.bin"]}"#), "{line}");
    assert_eq!(upscale_of(&line), p);

    // A sequence start: `after` absent means 0, no history on the wire.
    let start = upscale_of(r#"{"id": 3, "cmd": "upscale", "width": 4, "height": 2, "input": "i.bin", "out": "o.bin", "sequence": {"key": "k", "tag": 5}}"#);
    assert_eq!(start.sequence, Some(UpscaleSequence { key: "k".into(), after: 0, tag: 5, history: Vec::new() }));
    let line = Message::Request(Request { sched: None, id: 3, command: Command::Upscale(start) }).to_line().unwrap();
    assert!(!line.contains("history"), "{line}");
}

#[test]
fn the_reply_counts_replayed_frames() {
    let r: UpscaleReply = serde_json::from_str(r#"{"output": "o.bin", "width": 8}"#).unwrap();
    assert_eq!(r.replayed, 0);
    assert!(!serde_json::to_string(&r).unwrap().contains("replayed"));
    let r = UpscaleReply { replayed: 3, ..r };
    let back: UpscaleReply = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
    assert_eq!(back.replayed, 3);
}

/// The model lists only grow at the end; RealViformer is offered (not retired).
#[test]
fn realviformer_is_appended_and_offered() {
    assert_eq!(UPSCALE_MODELS.last(), Some(&"realviformer"));
    assert_eq!(OFFERED_UPSCALE_MODELS.last(), Some(&"realviformer"));
    assert!(!retired_model("realviformer"));
}
