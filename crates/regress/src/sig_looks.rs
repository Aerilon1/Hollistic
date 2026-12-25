//! Hollistic: the signature effects' looks (Radiant Glow, Flicker, Bokeh Blur, Facet
//! Trace, Pin Field) left the app with the Look browser, so `effect.applyWithLook` no longer knows
//! their ids. They are the engine's test data now (`engine/tests/data/sig_looks/*.json`); the perf
//! workloads pass the look object instead of the id (the workflows hold it inline).

use serde_json::Value;

const FILES: [&str; 5] = [
    include_str!("../../engine/tests/data/sig_looks/radiant_glow.json"),
    include_str!("../../engine/tests/data/sig_looks/flicker.json"),
    include_str!("../../engine/tests/data/sig_looks/bokeh.json"),
    include_str!("../../engine/tests/data/sig_looks/facet_trace.json"),
    include_str!("../../engine/tests/data/sig_looks/pin_field.json"),
];

/// The look `id` as `effect.applyWithLook`'s `look`: its object when it is a signature look, else
/// the id itself (the engine resolves it or says there is no such look).
pub fn look(id: &str) -> Value {
    FILES
        .iter()
        .filter_map(|text| serde_json::from_str::<Value>(text).ok())
        .filter_map(|doc| doc.get("looks").and_then(Value::as_array).cloned())
        .flatten()
        .find(|l| l.get("id").and_then(Value::as_str) == Some(id))
        .unwrap_or_else(|| Value::String(id.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_measured_look_is_a_signature_look() {
        for id in crate::perf::fx_rank::LOOKS.iter().chain(crate::perf::workloads::FX_LOOKS.iter()) {
            assert!(look(id).is_object(), "{id} is not in the signature looks");
        }
        assert_eq!(look("no/such"), Value::String("no/such".into()));
    }
}
