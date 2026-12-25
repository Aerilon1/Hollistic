//! Optical flow from the ML worker (`flow`) and `interp` on a flow the host sends
//! (`InterpParams::flow_file`).
//!
//! **Flow files** hold the GMFSS flow tensor as the flow graph returns it: `6 × gridH × gridW`
//! values, little-endian, channel-major (channel 0's rows, then channel 1's, …). Channels 0-1 are
//! `flow01` (x, y: frame A → B), 2-3 `flow10` (B → A), both **in pixels of the grid**, which is the
//! half-resolution zero-padded frame (`units: "halfPadded"`: the frames padded to `padW × padH`,
//! the grid `padW / 2 × padH / 2`); 4-5 are the splatting metrics `metric0`, `metric1` in
//! [-10, 10]. [`FlowFormat::F32`] stores float32; [`FlowFormat::I16`] stores i16 with the flow
//! channels at 1/16 px (`round(v × 16)`, ±2047.9 px) and the metrics at 1/1000
//! (`round(m × 1000)`). Never float16: it has 0.5 px steps above 1024 px of displacement.
//!
//! The only flow model was GMFSS Fortuna union's flow graph, which is gone: today's worker
//! answers `flow` with a bad request and RIFE ignores a `flowFile`. The messages stay so the wire
//! format is unchanged.

use serde::{Deserialize, Serialize};

use super::{is_false, is_three, three};

/// The units of a flow file's vectors: pixels of the half-resolution padded frame.
pub const FLOW_UNITS: &str = "halfPadded";

/// i16 flow files: vectors in 1/16 px.
pub const I16_FLOW_SCALE: f32 = 16.0;

/// i16 flow files: metrics in 1/1000.
pub const I16_METRIC_SCALE: f32 = 1000.0;

/// A flow file's sample format (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FlowFormat {
    /// float32 little-endian.
    #[default]
    F32,
    /// i16 little-endian: flow channels at 1/16 px, metrics at 1/1000.
    I16,
}

impl FlowFormat {
    /// Bytes per value.
    pub fn bytes(self) -> usize {
        match self {
            FlowFormat::F32 => 4,
            FlowFormat::I16 => 2,
        }
    }

    /// `values` (`6 × n`, channel-major) as a flow file's bytes.
    pub fn encode(self, values: &[f32]) -> Vec<u8> {
        let n = values.len() / 6;
        let mut out = Vec::with_capacity(values.len() * self.bytes());
        for (i, v) in values.iter().enumerate() {
            match self {
                FlowFormat::F32 => out.extend_from_slice(&v.to_le_bytes()),
                FlowFormat::I16 => {
                    let k = if n > 0 && i / n >= 4 { I16_METRIC_SCALE } else { I16_FLOW_SCALE };
                    let q = if v.is_finite() { (v * k).round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16 } else { 0 };
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        out
    }

    /// A flow file's bytes as `6 × n` values (`None`: not `6 × n` values of this format).
    pub fn decode(self, bytes: &[u8], n: usize) -> Option<Vec<f32>> {
        if bytes.len() != 6 * n * self.bytes() {
            return None;
        }
        Some(match self {
            FlowFormat::F32 => bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            FlowFormat::I16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
                .map(|(i, c)| f32::from(i16::from_le_bytes(*c)) / if i / n >= 4 { I16_METRIC_SCALE } else { I16_FLOW_SCALE })
                .collect(),
        })
    }
}

/// What `interp`'s `flowFile` replaces (two-graph models).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FlowReplace {
    /// The whole tensor (flows and metrics): the flow graph doesn't run.
    #[default]
    All,
    /// The flows (channels 0-3): the flow graph runs (or its kept output is used) for the metrics.
    FlowOnly,
}

/// `flow`: the optical flow of a pair of frames ([`FlowReply`]), written to `out` as a flow file
/// (the module docs). Frames travel and are kept by key as `interp`'s do, so a `flow` followed by
/// an `interp` of the same keys runs the flow graph once.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowParams {
    /// The flow model: a two-graph interpolation model whose flow graph runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub width: u32,
    pub height: u32,
    /// 3 (default) or 4: the frames' channels as `interp` sends them (alpha is ignored; a frame
    /// kept by an RGBA `interp` is found by its key with 4).
    #[serde(default = "three", skip_serializing_if = "is_three")]
    pub channels: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a_key: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_key: Option<u64>,
    /// The flow graph's scale: ≤ 0.5 runs the half-scale export; absent: 0.5 above 1920×1080, else 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// The flow file to write (replaced).
    pub out: String,
    #[serde(default, skip_serializing_if = "is_default_format")]
    pub format: FlowFormat,
}

fn is_default_format(f: &FlowFormat) -> bool {
    *f == FlowFormat::F32
}

/// `flow`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct FlowReply {
    /// The file written (empty with `miss`).
    pub output: String,
    /// A frame came without a file and the worker no longer holds its key: send both files.
    #[serde(skip_serializing_if = "is_false")]
    pub miss: bool,
    /// The tensor's grid: the half-resolution padded frame (`padW / 2 × padH / 2`).
    pub grid_w: u32,
    pub grid_h: u32,
    /// The size the frames were zero-padded to (right and bottom).
    pub pad_w: u32,
    pub pad_h: u32,
    /// The flow graph's scale (0.5 or 1).
    pub scale: f64,
    /// [`FLOW_UNITS`].
    pub units: String,
    /// The registry id of the flow graph.
    pub model: String,
    pub provider: String,
    pub ms: f64,
    /// How many of the two frames came from the worker's memory.
    pub reused: u8,
    /// The pair's flow came from the worker's memory (no flow graph run).
    #[serde(skip_serializing_if = "is_false")]
    pub kept: bool,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use serde_json::json;

    use super::*;
    use crate::{Command, InterpParams, InterpReply, Message, Request};

    fn round_trip(m: &Message) -> Message {
        Message::parse(&m.to_line().unwrap()).unwrap()
    }

    #[test]
    fn flow_requests_and_replies_round_trip() {
        let full = FlowParams {
            model: Some("gmfss-union".into()),
            width: 1000,
            height: 562,
            channels: 4,
            a: Some("a.bin".into()),
            b: None,
            a_key: Some(7),
            b_key: Some(u64::MAX),
            scale: Some(0.5),
            out: "f.bin".into(),
            format: FlowFormat::I16,
        };
        let bare = FlowParams { width: 8, height: 4, channels: 3, a_key: Some(1), b_key: Some(2), out: "f.bin".into(), ..FlowParams::default() };
        for p in [full, bare.clone()] {
            let m = Message::Request(Request { sched: None, id: 3, command: Command::Flow(p) });
            assert_eq!(round_trip(&m), m);
        }
        let line = Message::Request(Request { sched: None, id: 3, command: Command::Flow(bare) }).to_line().unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v, json!({"id": 3, "cmd": "flow", "width": 8, "height": 4, "aKey": 1, "bKey": 2, "out": "f.bin"}));
        let reply = FlowReply {
            output: "f.bin".into(),
            miss: false,
            grid_w: 512,
            grid_h: 288,
            pad_w: 1024,
            pad_h: 576,
            scale: 1.0,
            units: FLOW_UNITS.into(),
            model: "gmfss-union-flow-fp32".into(),
            provider: "cuda".into(),
            ms: 3.5,
            reused: 2,
            kept: true,
        };
        let v = serde_json::to_value(&reply).unwrap();
        assert_eq!((v["gridW"].clone(), v["padH"].clone(), v["units"].clone(), v["kept"].clone()), (json!(512), json!(576), json!("halfPadded"), json!(true)));
        assert!(v.get("miss").is_none());
        assert_eq!(serde_json::from_value::<FlowReply>(v).unwrap(), reply);
        // A miss from an older reply shape: absent fields read as defaults.
        let miss: FlowReply = serde_json::from_value(json!({"miss": true, "future": 1})).unwrap();
        assert!(miss.miss && miss.output.is_empty() && !miss.kept);
    }

    /// An `interp` without the flow fields serialises exactly as in earlier versions (the pinned line);
    /// with them, they round-trip; unknown fields are ignored.
    #[test]
    fn interp_flow_fields_are_optional() {
        let p = InterpParams {
            model: Some("gmfss-union".into()),
            width: 8,
            height: 4,
            channels: 3,
            a_key: Some(1),
            b_key: Some(2),
            t: vec![0.5],
            out: vec!["o.bin".into()],
            half: true,
            ..InterpParams::default()
        };
        let line = Message::Request(Request { sched: None, id: 9, command: Command::Interp(p.clone()) }).to_line().unwrap();
        assert_eq!(line, r#"{"id":9,"cmd":"interp","model":"gmfss-union","width":8,"height":4,"aKey":1,"bKey":2,"t":[0.5],"out":["o.bin"]}"#);
        let with = InterpParams { flow_file: Some("f.bin".into()), flow_format: Some(FlowFormat::I16), flow_replace: Some(FlowReplace::FlowOnly), ..p };
        let m = Message::Request(Request { sched: None, id: 9, command: Command::Interp(with) });
        let line = m.to_line().unwrap();
        assert!(line.contains(r#""flowFile":"f.bin","flowFormat":"i16","flowReplace":"flowOnly""#), "{line}");
        assert_eq!(round_trip(&m), m);
        let Message::Request(r) = Message::parse(r#"{"id":1,"cmd":"interp","width":4,"height":2,"t":0.5,"out":"o","flowFile":"f","later":true}"#).unwrap()
        else {
            panic!()
        };
        let Command::Interp(p) = r.command else { panic!() };
        assert_eq!((p.flow_file.as_deref(), p.flow_format, p.flow_replace), (Some("f"), None, None));
        // The reply: `flowUsed` only when true; an older reply reads as false.
        let r = InterpReply { flow_used: false, ..InterpReply::default() };
        assert!(serde_json::to_value(&r).unwrap().get("flowUsed").is_none());
        let r: InterpReply = serde_json::from_value(json!({"outputs": ["o"], "flowUsed": true})).unwrap();
        assert!(r.flow_used);
        let r: InterpReply = serde_json::from_value(json!({"outputs": ["o"]})).unwrap();
        assert!(!r.flow_used);
        assert_eq!(Command::Flow(FlowParams::default()).family(), Command::Interp(InterpParams::default()).family());
    }

    /// float32 files are exact; i16 files hold flows at 1/16 px and metrics at 1/1000, saturating.
    #[test]
    fn flow_files_encode_and_decode() {
        let n = 3;
        let v: Vec<f32> = vec![0.04, -1.5, 2047.0, 1.0, 2.0, 3.0, -0.5, 4000.0, f32::NAN, 0.0, 1.0, 2.0, 9.9994, -10.0, 0.0004, 1.0, 2.0, 3.0];
        let f = FlowFormat::F32.decode(&FlowFormat::F32.encode(&v), n).unwrap();
        assert_eq!(f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let bytes = FlowFormat::I16.encode(&v);
        assert_eq!(bytes.len(), 6 * n * 2);
        let q = FlowFormat::I16.decode(&bytes, n).unwrap();
        assert_eq!(q[0], 0.0625, "1/16 px");
        assert_eq!((q[1], q[2]), (-1.5, 2047.0));
        assert_eq!(q[7], 2047.9375, "saturates");
        assert_eq!(q[8], 0.0, "not finite: 0");
        assert_eq!((q[12], q[13], q[14]), (9.999, -10.0, 0.0), "metrics at 1/1000");
        assert!(FlowFormat::I16.decode(&bytes, n + 1).is_none());
        assert!(FlowFormat::F32.decode(&bytes, n).is_none());
    }
}
