//! The looks of the signature effects (Radiant Glow, Flicker, Bokeh Blur, Facet
//! Trace, Pin Field). Hollistic took them out of the app with the Look browser; they are
//! test data now (`tests/data/sig_looks/*.json`), applied as look objects. Their golden images are
//! in `effectcraft-gpu` (`tests_fx_sig_looks`), and the `signature-looks` regress workflow renders
//! them.

use std::collections::BTreeSet;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::PropGroup;
use effectcraft_time::Tick;

use effectcraft_engine::looks::*;

const GLOW: &str = effectcraft_effects::radiant_glow::ID;
const FLICKER: &str = effectcraft_effects::flicker::ID;
const BOKEH: &str = effectcraft_effects::bokeh::ID;
const PIN_FIELD: &str = effectcraft_effects::pinfield::ID;
const FACET: &str = effectcraft_effects::facet::ID;

/// The look ids each effect ships, in file order. They are stored in users' favourites and recent
/// lists: never change one, only append.
const EXPECTED: &[(&str, &[&str])] = &[
    (GLOW, &["soft-halo", "neon", "atmospheric", "sun-wrap", "anamorphic-streak", "dreamy", "hype"]),
    (FLICKER, &["old-film", "fluorescent", "candle", "strobe-hit", "power-surge", "hologram", "subtle-life"]),
    (BOKEH, &["soft-dream", "hex-bokeh-city", "anamorphic-oval", "bubble-rims", "defocus-pull"]),
    (PIN_FIELD, &["audio-lines", "luma-terrain", "spectrum-wall", "point-cloud", "pin-screen", "wire-mesh"]),
    (FACET, &["low-poly", "stained-glass", "crystal", "wireframe", "vector-poster", "build-on", "shatter"]),
];

/// The look files (test data since Hollistic).
const FILES: &[(&str, &str)] = &[
    ("radiant_glow.json", include_str!("../data/sig_looks/radiant_glow.json")),
    ("flicker.json", include_str!("../data/sig_looks/flicker.json")),
    ("bokeh.json", include_str!("../data/sig_looks/bokeh.json")),
    ("facet_trace.json", include_str!("../data/sig_looks/facet_trace.json")),
    ("pin_field.json", include_str!("../data/sig_looks/pin_field.json")),
];

fn sig_looks() -> &'static [Look] {
    static LOOKS: std::sync::OnceLock<Vec<Look>> = std::sync::OnceLock::new();
    LOOKS.get_or_init(|| FILES.iter().flat_map(|(file, text)| parse_builtin_file(file, text)).collect())
}

fn find_sig(id: &str) -> Option<&'static Look> {
    sig_looks().iter().find(|l| l.id == id)
}

fn looks_of(effect: &str) -> Vec<&'static Look> {
    sig_looks().iter().filter(|l| l.effect.as_deref() == Some(effect)).collect()
}

fn fresh(spec: &effectcraft_effects::EffectSpec, size: [f64; 2]) -> PropGroup {
    let mut next = 1;
    effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, size)
}

#[test]
fn look_ids_are_unique_and_stable() {
    for (effect, slugs) in EXPECTED {
        let ids: Vec<&str> = looks_of(effect).iter().map(|l| l.id.as_str()).collect();
        let want: Vec<String> = slugs.iter().map(|s| format!("{effect}/{s}")).collect();
        assert_eq!(ids, want, "{effect}");
    }
    let all: Vec<&str> = sig_looks().iter().map(|l| l.id.as_str()).collect();
    let unique: BTreeSet<&str> = all.iter().copied().collect();
    assert_eq!(unique.len(), all.len(), "duplicate built-in ids: {all:?}");
    // The id is the effect id and the slug of the name.
    for l in EXPECTED.iter().flat_map(|(e, _)| looks_of(e)) {
        let effect = l.effect.as_deref().unwrap_or_default();
        assert_eq!(l.id, format!("{effect}/{}", slug(&l.name)), "{}", l.id);
    }
}

#[test]
fn every_look_names_a_registered_effect_and_param() {
    for (effect, slugs) in EXPECTED {
        let spec = effectcraft_effects::find(effect).unwrap_or_else(|| panic!("{effect} is not registered"));
        let looks = looks_of(effect);
        assert_eq!(looks.len(), slugs.len(), "{effect}");
        for l in looks {
            assert_eq!(l.kind, LookKind::EffectLook, "{}", l.id);
            assert_eq!(l.version, effect_version(effect), "{}", l.id);
            assert!(!l.tags.is_empty(), "{}: tags", l.id);
            assert!(!l.absolute_points(), "{}: built-in points are fractions", l.id);
            let params = l.params();
            assert_eq!(params.len(), l.payload["params"].as_array().map(Vec::len).unwrap_or(0), "{}: every entry parses", l.id);
            assert!(!params.is_empty(), "{}", l.id);
            let paths: BTreeSet<&str> = params.iter().map(|p| p.path.as_str()).collect();
            assert_eq!(paths.len(), params.len(), "{}: a param twice", l.id);
            let keep = l.keep();
            for n in &params {
                let ps = spec.params.iter().find(|ps| ps.id == n.path).unwrap_or_else(|| panic!("{}: no param `{}` on {effect}", l.id, n.path));
                assert!(!is_context(spec, ps, &keep), "{}: `{}` is a context param", l.id, n.path);
            }
            // The look applies completely on a fresh instance, at any layer size (popup indices in range, kinds
            // fitting, keys fitting).
            for size in [[320.0, 180.0], [1920.0, 1080.0], [3840.0, 2160.0]] {
                let mut g = fresh(spec, size);
                let r = apply_to_group(&mut g, spec, l, size, Tick::ZERO);
                assert!(r.skipped.is_empty(), "{} at {size:?}: {:?}", l.id, r.skipped);
                assert_eq!(r.set, params.len(), "{} at {size:?}", l.id);
            }
        }
    }
}

#[test]
fn looks_are_different_from_the_default_and_from_each_other() {
    for (effect, _) in EXPECTED {
        let spec = effectcraft_effects::find(effect).unwrap();
        let size = [1920.0, 1080.0];
        let default = fresh(spec, size);
        let mut seen: Vec<(String, Vec<String>)> = vec![];
        for l in looks_of(effect) {
            let mut g = fresh(spec, size);
            apply_to_group(&mut g, spec, l, size, Tick::ZERO);
            let state: Vec<String> = spec
                .params
                .iter()
                .filter_map(|ps| {
                    g.prop(ps.id).map(|pr| format!("{}={:?}{:?}", ps.id, pr.value, pr.keys.iter().map(|k| (k.time, &k.value)).collect::<Vec<_>>()))
                })
                .collect();
            let base: Vec<String> = spec
                .params
                .iter()
                .filter_map(|ps| {
                    default.prop(ps.id).map(|pr| format!("{}={:?}{:?}", ps.id, pr.value, pr.keys.iter().map(|k| (k.time, &k.value)).collect::<Vec<_>>()))
                })
                .collect();
            assert_ne!(state, base, "{} is the effect's default", l.id);
            if let Some((other, _)) = seen.iter().find(|(_, s)| *s == state) {
                panic!("{} and {other} are the same look", l.id);
            }
            seen.push((l.id.clone(), state));
        }
    }
}

#[test]
fn defocus_pull_animates_the_radius_from_the_look_start() {
    let spec = effectcraft_effects::find(BOKEH).unwrap();
    let l = find_sig("ec.blur.bokeh/defocus-pull").unwrap();
    let size = [1920.0, 1080.0];
    let start = Tick::from_seconds_f64(2.0);
    let mut g = fresh(spec, size);
    let r = apply_to_group(&mut g, spec, l, size, start);
    assert!(r.skipped.is_empty(), "{:?}", r.skipped);
    let radius = g.prop("radius").unwrap();
    let times: Vec<Tick> = radius.keys.iter().map(|k| k.time).collect();
    assert_eq!(times, vec![start, start + Tick::from_seconds_f64(1.0)], "keys land relative to the look start");
    let values: Vec<KV> = radius.keys.iter().map(|k| k.value.clone()).collect();
    assert_eq!(values, vec![KV::Scalar(60.0), KV::Scalar(4.0)]);
    // The other looks do not animate anything (but Facet Trace's Build-On and
    // Shatter, keyed by design).
    let keyed = ["ec.stylize.facettrace/build-on", "ec.stylize.facettrace/shatter"];
    for (effect, _) in EXPECTED {
        for other in looks_of(effect).into_iter().filter(|o| o.id != l.id && !keyed.contains(&o.id.as_str())) {
            assert!(other.params().iter().all(|p| p.keys.is_empty() && p.expression.is_none()), "{} animates", other.id);
        }
    }
}

#[test]
fn signature_looks_apply_through_the_command() {
    // `effect.applyWithLook` with the look object on a fresh layer is what W7 runs.
    let store = std::sync::Arc::new(effectcraft_engine::config::MemoryConfig::default());
    let cfg: std::sync::Arc<dyn effectcraft_engine::config::ConfigStore> = store;
    let mut s = effectcraft_engine::Session { config: Some(cfg), ..Default::default() };
    let cid =
        s.execute("comp.new", serde_json::json!({"name": "C", "width": 160, "height": 90, "frameRate": 24, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
    for (effect, slugs) in EXPECTED {
        for slug in *slugs {
            let lid = s.execute("layer.newSolid", serde_json::json!({"comp": cid, "name": "S", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
            let id = format!("{effect}/{slug}");
            // Hollistic: no longer built in, so the id alone is refused (nothing added) …
            assert!(s.execute("effect.applyWithLook", serde_json::json!({"comp": cid, "layers": [lid], "look": id})).is_err(), "{id} is built in");
            // … and the look object applies.
            let look = find_sig(&id).unwrap().to_json();
            let r = s.execute("effect.applyWithLook", serde_json::json!({"comp": cid, "layers": [lid], "look": look})).unwrap();
            assert_eq!(r["look"], id, "{r}");
            assert_eq!(r["applied"][0]["skipped"].as_array().map(Vec::len), Some(0), "{id}: {r}");
        }
    }
}

/// Every built-in look keeps each slider value (and key value) inside the
/// parameter's valid range, so the look shows what Effect Controls would let a user type.
#[test]
fn look_values_stay_inside_the_param_ranges() {
    let mut bad = vec![];
    for (effect, _) in EXPECTED {
        let spec = effectcraft_effects::find(effect).unwrap();
        for l in looks_of(effect) {
            for n in l.params() {
                let Some(ps) = spec.params.iter().find(|ps| ps.id == n.path) else { continue };
                let effectcraft_project::ParamUi::Slider { min, max, .. } = ps.ui else { continue };
                for v in std::iter::once(&n.value).chain(n.keys.iter().map(|k| &k.value)) {
                    if let KV::Scalar(x) = v
                        && !(min..=max).contains(x)
                    {
                        bad.push(format!("{} {} = {x} outside {min}..{max}", l.id, n.path));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
