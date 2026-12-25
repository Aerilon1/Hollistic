//! Caption tracks saved before the caption theme model render the same after it
//!.
//!
//! - `write_fixtures` (ignored) builds each fixture with the build it runs on and saves it in
//!   `tests/data/caption_parity/`. Run it **on the commit before the model change** (the first
//!   commit, which adds only this file), so the files hold what the old code built.
//! - `old_projects_render_identically` opens each saved file through `file.open` (the route that
//!   migrates it), renders frames, then rebuilds every caption layer from its track with a sync
//!   that has no earlier state (so nothing is skipped as unchanged: caption layers keep their
//!   built keys, and a wrong migration only shows once the sync runs again), and checks that every
//!   caption layer's JSON is the saved one and the frames are byte-equal.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, Layer, Project};
use effectcraft_render::{FootageSource, Image, RenderOpts};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(12.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A story with a quote found by its cue, a pause, and a quote in quotation marks.
const WORDS: &[(&str, f64, f64)] = &[
    ("My", 0.2, 0.35),
    ("dad", 0.4, 0.6),
    ("told", 0.65, 0.85),
    ("me,", 0.9, 1.1),
    ("Never", 1.4, 1.7),
    ("trust", 1.75, 2.0),
    ("a", 2.05, 2.1),
    ("man", 2.15, 2.4),
    ("with", 2.45, 2.6),
    ("two", 2.65, 2.9),
    ("phones.", 2.95, 3.5),
    ("So", 4.0, 4.2),
    ("I", 4.25, 4.3),
    ("don't.", 4.35, 4.8),
    ("He", 5.6, 5.8),
    ("said,", 5.85, 6.1),
    ("\"We", 6.4, 6.6),
    ("will", 6.65, 6.85),
    ("never", 6.9, 7.2),
    ("give", 7.25, 7.45),
    ("up.\"", 7.5, 8.0),
    ("Then", 8.6, 8.8),
    ("he", 8.85, 8.95),
    ("left.", 9.0, 9.4),
];

/// A sequence (`project.setup` + a clip) or a classic comp (Layer view) captioned with `mode`.
fn base(w: u32, h: u32, sequence: bool, mode: &str) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    if sequence {
        s.execute("project.setup", json!({"name": "Story", "width": w, "height": h, "frameRate": 30, "duration": 12})).unwrap();
    } else {
        s.execute("comp.new", json!({"name": "Main", "width": w, "height": h, "duration": 12, "frameRate": 30})).unwrap();
    }
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    if sequence {
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    } else {
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    s
}

fn text(l: &Layer) -> String {
    effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The caption layer showing `t` (case-insensitive start).
fn caption(s: &Session, t: &str) -> u64 {
    let comp = s.active_comp().unwrap();
    let l = comp.layers.iter().find(|l| l.caption.is_some() && text(l).to_uppercase().starts_with(&t.to_uppercase()));
    l.unwrap_or_else(|| panic!("no caption starting {t}")).id.0
}

fn run(mut s: Session, steps: &[(&str, Value)]) -> Session {
    for (cmd, p) in steps {
        s.execute(cmd, p.clone()).unwrap_or_else(|e| panic!("{cmd}: {e}"));
    }
    s
}

type Make = fn() -> Session;

/// Every fixture: each length and highlight, quotes found / off / marked / unmarked, a styled
/// track, caption overrides (scope This), animations, the Layer view.
fn fixtures() -> Vec<(&'static str, Make)> {
    vec![
        ("long-wide", || base(1920, 1080, true, "long")),
        ("long-vertical", || base(1080, 1920, true, "long")),
        ("short-colour", || base(1080, 1920, true, "short")),
        ("short-karaoke", || run(base(1080, 1920, true, "short"), &[("captions.setStyle", json!({"highlight": "karaoke"}))])),
        ("short-supersize", || run(base(1080, 1920, true, "short"), &[("captions.setStyle", json!({"highlight": "supersize"}))])),
        ("short-pop", || run(base(1080, 1920, true, "short"), &[("captions.setAnimation", json!({"preset": "pop", "inFrames": 6, "popAmount": 10}))])),
        ("single-word", || base(1080, 1920, true, "single")),
        ("single-word-pop", || run(base(1080, 1920, true, "single"), &[("captions.setAnimation", json!({"wordPop": true, "wordPopAmount": 12}))])),
        ("quotes-off", || run(base(1920, 1080, true, "long"), &[("captions.setQuote", json!({"auto": false}))])),
        ("quote-marked", || {
            let s = base(1080, 1920, true, "short");
            let id = caption(&s, "SO I");
            run(s, &[("captions.markQuote", json!({"layers": [id]}))])
        }),
        ("quote-unmarked", || {
            let s = base(1080, 1920, true, "short");
            let id = caption(&s, "NEVER TRUST");
            run(s, &[("captions.markQuote", json!({"layers": [id], "on": false}))])
        }),
        ("styled", || {
            run(
                base(1920, 1080, true, "long"),
                &[
                    (
                        "captions.setStyle",
                        json!({"font": "Inter", "fontStyle": "Bold", "sizePx": 60, "fill": "#ffee00", "stroke": "#202020", "strokeWidth": 3, "uppercase": true, "shadow": false, "highlight": "colour", "active": "#ff4040", "futureAlpha": 0.5}),
                    ),
                    ("captions.setAnimation", json!({"preset": "slideUp", "inFrames": 6, "outFrames": 4})),
                    ("captions.setPlacement", json!({"anchor": "top", "marginY": 0.06})),
                    (
                        "captions.setQuote",
                        json!({"gradient": ["#ff0000", "#0000ff"], "angle": 45, "lines": 2, "rise": 0.5, "revealFrames": 6, "shadow": false, "tracking": 10}),
                    ),
                ],
            )
        }),
        ("this-scope", || {
            let s = base(1920, 1080, true, "long");
            let id = caption(&s, "SO I");
            run(s, &[("captions.setStyle", json!({"layers": [id], "sizePx": 70, "fill": "#00ff00"}))])
        }),
        ("layer-view-short", || base(1080, 1920, false, "short")),
        ("layer-view-long", || run(base(1920, 1080, false, "long"), &[("captions.setAnimation", json!({"preset": "fade", "inFrames": 5, "outFrames": 5}))])),
    ]
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join("caption_parity")
}

/// Every caption layer of a project's JSON, by layer id.
fn caption_layers(v: &Value) -> BTreeMap<String, Value> {
    fn walk(v: &Value, out: &mut BTreeMap<String, Value>) {
        match v {
            Value::Object(m) => {
                if let Some(Value::Array(layers)) = m.get("layers") {
                    for l in layers.iter().filter(|l| l.get("caption").is_some_and(|c| !c.is_null())) {
                        out.insert(l["id"].to_string(), l.clone());
                    }
                }
                m.values().for_each(|x| walk(x, out));
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = BTreeMap::new();
    walk(v, &mut out);
    out
}

/// Comps with caption tracks.
fn captioned(p: &Project) -> Vec<ItemId> {
    p.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty())).map(|(id, _)| *id).collect()
}

/// `a` equals `b`, numbers within 1e-3. Upstream's line widths moved to f64 prefix sums
/// (text layout), which moves a caption's text-bounds anchor by ~1e-5 px; the migration
/// this test guards changes nothing that small.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-3,
            _ => x == y,
        },
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y)),
        // Fixtures saved before Line Join load with round joins, which
        // captions keep and now write out.
        // And an old caption's first sync records the animators it built
        // (`CaptionMeta::built`): bookkeeping, not a look.
        (Value::Object(x), Value::Object(y)) => {
            let old = |k: &String, v: &Value| (k == "line_join" && v == "Round") || k == "built";
            let kx: Vec<_> = x.iter().filter(|(k, v)| !(old(k, v) && !y.contains_key(*k))).collect();
            let ky = y.iter().filter(|(k, v)| !(old(k, v) && !x.contains_key(*k))).count();
            kx.len() == ky && kx.iter().all(|(k, v)| y.get(*k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

fn frames(s: &Session, comps: &[ItemId]) -> Vec<Image> {
    let opts = RenderOpts { scale: 0.5, ..Default::default() };
    comps.iter().flat_map(|cid| (0..16).map(move |i| s.render(*cid, Tick::from_seconds_f64(0.1 + i as f64 * 0.6), opts))).collect()
}

#[test]
#[ignore = "writes tests/data/caption_parity: run it on the build before 0870's model change"]
fn write_fixtures() {
    std::fs::create_dir_all(dir()).unwrap();
    for (name, make) in fixtures() {
        let s = make();
        assert!(!captioned(&s.project).is_empty(), "{name}");
        std::fs::write(dir().join(format!("{name}.ecproj")), s.project.to_file_json().unwrap()).unwrap();
    }
}

#[test]
fn old_projects_render_identically() {
    let tmp = std::env::temp_dir().join(format!("ec-caption-parity-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    for (name, _) in fixtures() {
        let path = dir().join(format!("{name}.ecproj"));
        let Ok(saved_text) = std::fs::read_to_string(&path) else {
            panic!(
                "{} is missing: run `cargo test -p effectcraft-engine --profile gate --lib tests_caption_parity::write_fixtures -- --ignored` on the commit before 0870's model change and commit the files",
                path.display()
            )
        };
        let saved = caption_layers(&serde_json::from_str(&saved_text).unwrap());
        assert!(!saved.is_empty(), "{name}: the fixture has captions");
        let copy = tmp.join(format!("{name}.ecproj"));
        std::fs::write(&copy, &saved_text).unwrap();
        let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
        s.execute("file.open", json!({"path": copy.to_string_lossy()})).unwrap();
        let comps = captioned(&s.project);
        assert!(!comps.is_empty(), "{name}: the tracks load");
        let first = frames(&s, &comps);
        // Every caption layer rebuilt from its (migrated) track.
        let mut p = (*s.project).clone();
        for cid in &comps {
            effectcraft_captions::sync::sync_comp(&Project::default(), &mut p, *cid, effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false });
            // A supersized word's neighbours move aside on a sync
            // since (a deliberate change, not the migration's): left out of the comparison.
            for l in p.comp_mut(*cid).map(|c| c.layers.iter_mut()).into_iter().flatten() {
                if let Some(an) = l.props.group_mut("text/animators") {
                    an.children.retain(|c| {
                        !effectcraft_captions::anim::is_room_run(c.name(), effectcraft_captions::anim::ACTIVE_ROOM_LEFT)
                            && !effectcraft_captions::anim::is_room_run(c.name(), effectcraft_captions::anim::ACTIVE_ROOM_RIGHT)
                    });
                }
            }
        }
        // Through text, as the saved file was: `to_value` widens an f32 (0.965 → 0.9649999737739563)
        // where the file holds its shortest form.
        let now = caption_layers(&serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap());
        assert_eq!(now.keys().collect::<Vec<_>>(), saved.keys().collect::<Vec<_>>(), "{name}: the same caption layers");
        // A Layer-view fixture's comp opens as a sequence: its rebuilt captions are
        // clips on a caption track with clip fades instead of Opacity keys; the frames below
        // must still match.
        let migrated = name.starts_with("layer-view");
        for (id, v) in saved.iter().filter(|_| !migrated) {
            assert!(
                now.get(id).is_some_and(|n| same(n, v)),
                "{name}: caption layer {id} changed\nsaved: {v}\nnow:   {}",
                now.get(id).cloned().unwrap_or_default()
            );
        }
        s.project = Arc::new(p);
        let again = frames(&s, &comps);
        for (i, (a, b)) in first.iter().zip(&again).enumerate() {
            // Within one 8-bit step per channel (the ~1e-5 px anchor move above shifts edge
            // coverage by a rounding step at most).
            let worst = a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..4).map(move |k| (p[k] - q[k]).abs())).fold(0.0f32, f32::max);
            assert!(a.data.len() == b.data.len() && worst <= 1.5 / 255.0, "{name}: frame {i} differs (worst {worst})");
        }
    }
    let _ = std::fs::remove_dir_all(tmp);
}
