//! `cache.json` in the config store: the per-kind floors. The total budget is **not** here: it
//! stays Settings ▸ Disk ▸ Maximum Disk Cache Size (a later step reads it).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::kind::{GIB, Kind};

pub const CONFIG_FILE: &str = "cache.json";
pub const CONFIG_VERSION: u32 = 1;

/// The settings in `cache.json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheConfig {
    pub version: u32,
    /// Floors in GB (GiB) by kind id. Unknown ids are kept (a newer build's kinds aren't lost) but
    /// unused; negative or non-finite values are ignored.
    pub floors_gb: BTreeMap<String, f64>,
    /// Keys this build doesn't know, written back unchanged.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig { version: CONFIG_VERSION, floors_gb: BTreeMap::new(), extra: Map::new() }
    }
}

/// The lenient on-disk shape: a floor that isn't a number doesn't make the whole file corrupt.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct Raw {
    version: Option<u32>,
    floors_gb: BTreeMap<String, Value>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn valid_floor(v: f64) -> bool {
    v.is_finite() && v >= 0.0
}

impl CacheConfig {
    /// The config from `cache.json`'s text (`None`: no file). Missing → defaults; corrupt →
    /// defaults and a warning for the caller to log, never a panic. Bad floors of known kinds are
    /// dropped with a warning; the rest of the file is kept.
    pub fn parse(text: Option<&str>) -> (CacheConfig, Option<String>) {
        let Some(text) = text else { return (CacheConfig::default(), None) };
        let raw: Raw = match serde_json::from_str(text) {
            Ok(r) => r,
            Err(e) => return (CacheConfig::default(), Some(format!("{CONFIG_FILE} is damaged ({e}); using the default cache floors"))),
        };
        let mut bad = vec![];
        let mut floors_gb = BTreeMap::new();
        for (id, v) in raw.floors_gb {
            match v.as_f64() {
                Some(gb) if valid_floor(gb) => {
                    floors_gb.insert(id, gb);
                }
                // Unknown kinds keep valid numbers only; a known kind's bad floor is reported.
                _ if Kind::from_id(&id).is_some() => bad.push(format!("{id} ({v})")),
                _ => {}
            }
        }
        let warning = (!bad.is_empty()).then(|| format!("{CONFIG_FILE}: ignored bad floors: {}; using the defaults for them", bad.join(", ")));
        (CacheConfig { version: raw.version.unwrap_or(CONFIG_VERSION), floors_gb, extra: raw.extra }, warning)
    }

    /// The text to write back (pretty JSON).
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// Whether `kind`'s floor was set (else it is the kind's default).
    pub fn configured(&self, kind: Kind) -> bool {
        self.floors_gb.get(kind.id()).is_some_and(|gb| valid_floor(*gb))
    }

    /// The floor of `kind` in bytes: configured, else the kind's default.
    pub fn floor(&self, kind: Kind) -> u64 {
        match self.floors_gb.get(kind.id()) {
            Some(&gb) if valid_floor(gb) => (gb * GIB as f64) as u64,
            _ => kind.info().default_floor,
        }
    }

    /// Set (`Some`, in GB) or clear (`None`: back to the default) a kind's floor. Negative or
    /// non-finite values clear it.
    pub fn set_floor(&mut self, kind: Kind, gb: Option<f64>) {
        match gb.filter(|v| valid_floor(*v)) {
            Some(v) => {
                self.floors_gb.insert(kind.id().to_string(), v);
            }
            None => {
                self.floors_gb.remove(kind.id());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::kind::MIB;

    #[test]
    fn cache_json_defaults_when_missing_or_corrupt() {
        let (c, w) = CacheConfig::parse(None);
        assert_eq!(c, CacheConfig::default());
        assert_eq!(w, None);
        for k in Kind::ALL {
            assert_eq!(c.floor(k), k.info().default_floor, "{k:?}");
        }
        assert_eq!(c.floor(Kind::Render), 20 * GIB);
        assert_eq!(c.floor(Kind::Peaks), 256 * MIB);
        for bad in ["", "{", "not json", "[1, 2]", "42", "{\"version\": \"one\"}", "{\"floorsGb\": [1]}"] {
            let (c, w) = CacheConfig::parse(Some(bad));
            assert_eq!(c, CacheConfig::default(), "{bad:?}");
            assert!(w.as_deref().is_some_and(|w| w.contains(CONFIG_FILE)), "{bad:?}: {w:?}");
        }
        let (c, w) = CacheConfig::parse(Some("{}"));
        assert_eq!((c, w), (CacheConfig::default(), None));
        assert_eq!(CONFIG_FILE, "cache.json");
    }

    #[test]
    fn unknown_kinds_round_trip() {
        let text = r#"{"version": 1, "floorsGb": {"depth": 3.5, "hologram": 7}, "laterSetting": {"a": [1, 2]}}"#;
        let (c, w) = CacheConfig::parse(Some(text));
        assert_eq!(w, None);
        assert_eq!(c.floor(Kind::Depth), (3.5 * GIB as f64) as u64);
        let json = c.to_json();
        let back: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back["floorsGb"]["hologram"], 7.0);
        assert_eq!(back["floorsGb"]["depth"], 3.5);
        assert_eq!(back["laterSetting"]["a"][1], 2);
        assert_eq!(back["version"], 1);
        let (again, w) = CacheConfig::parse(Some(&json));
        assert_eq!(w, None);
        assert_eq!(again, c);
    }

    #[test]
    fn bad_floors_fall_back() {
        let text = r#"{"floorsGb": {"depth": -3, "flow": "x", "thumbs": null, "upscale": 1.5, "render": 0}}"#;
        let (c, w) = CacheConfig::parse(Some(text));
        assert_eq!(c.floor(Kind::Depth), Kind::Depth.info().default_floor);
        assert_eq!(c.floor(Kind::Flow), Kind::Flow.info().default_floor);
        assert_eq!(c.floor(Kind::Thumbs), Kind::Thumbs.info().default_floor);
        assert_eq!(c.floor(Kind::Upscale), (1.5 * GIB as f64) as u64);
        assert_eq!(c.floor(Kind::Render), 0, "zero is a valid floor");
        let w = w.unwrap();
        assert!(w.contains("depth") && w.contains("flow") && w.contains("thumbs") && !w.contains("upscale"), "{w}");
        assert_eq!(c.version, CONFIG_VERSION);
        // Programmatic bad values never reach the file, and floor() ignores them anyway.
        let mut c = CacheConfig::default();
        c.set_floor(Kind::Depth, Some(f64::NAN));
        c.set_floor(Kind::Flow, Some(-1.0));
        c.set_floor(Kind::Thumbs, Some(0.5));
        assert_eq!(c.floors_gb.len(), 1);
        assert_eq!(c.floor(Kind::Thumbs), GIB / 2);
        c.floors_gb.insert("depth".into(), f64::INFINITY);
        assert_eq!(c.floor(Kind::Depth), Kind::Depth.info().default_floor);
        c.set_floor(Kind::Thumbs, None);
        assert_eq!(c.floor(Kind::Thumbs), Kind::Thumbs.info().default_floor);
    }
}
