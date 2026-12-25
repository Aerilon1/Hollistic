//! `cache.status`, `cache.purge`, `cache.setLimits`, `cache.openFolder`, the
//! Edit ▸ Purge ▸ AI Caches... row and the disk purges that also clear the AI kinds.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;
use std::sync::Arc;

use effectcraft_cachestore::kind::GIB;
use effectcraft_cachestore::{Codec, FileStore, JobScratch, JobsStore, Key, Kind, Managed, Store, Stored};
use effectcraft_effects::roto::FrameSeg;
use serde_json::{Value, json};

use super::file_url;
use crate::cache_budget::tests::{TempDir, opts, rig, roomy, session, touch};
use crate::cache_budget::{status, test_budgeter};
use crate::{EngineError, Event, Session};

fn toasts(s: &mut Session) -> Vec<String> {
    s.drain_events()
        .into_iter()
        .filter_map(|e| match e {
            Event::Toast { message, .. } => Some(message),
            _ => None,
        })
        .collect()
}

#[test]
fn the_commands_are_registered_with_their_parameter_docs() {
    let spec = |id: &str| crate::commands::find(id).unwrap();
    assert_eq!(spec("cache.status").params, "{}");
    assert!(!spec("cache.status").journal);
    assert!(spec("cache.purge").params.starts_with("{kind?: ai|all|<kind id> (default ai"), "{}", spec("cache.purge").params);
    assert_eq!(spec("cache.purge").menu, ["Edit", "Purge"]);
    assert_eq!(spec("cache.setLimits").params, "{totalGb?, floors?: {kind: gb}}");
    assert_eq!(spec("cache.openFolder").params, "{kind}");
    assert_eq!(crate::commands::accepted_params(spec("cache.setLimits").params).unwrap(), ["totalGb", "floors"]);
    assert_eq!(crate::commands::accepted_params(spec("cache.purge").params).unwrap(), ["kind", "keepDepth", "dryRun", "wait"]);
}

#[test]
fn edit_purge_lists_ai_caches_after_all_disk_cache() {
    let entries = crate::menus::entries();
    let purge: Vec<_> = entries.iter().filter(|(path, _)| path.iter().map(String::as_str).eq(["Edit", "Purge"])).map(|(_, e)| e).collect();
    let at = purge.iter().position(|e| e.command == "cache.purge").expect("Edit > Purge lists AI Caches...");
    assert_eq!(purge[at].label, "AI Caches...");
    assert_eq!(purge[at].params, json!({"kind": "ai"}));
    assert_eq!(purge[at - 1].label, "All Disk Cache...");
    assert_eq!(purge[at - 1].command, "edit.purge");
}

#[test]
fn without_caches_status_says_unavailable_and_purge_is_disabled() {
    let mut s = Session::default();
    assert_eq!(s.execute("cache.status", json!({})).unwrap(), json!({"available": false}));
    assert!(!s.is_enabled("cache.purge") && !s.is_enabled("cache.openFolder"));
    assert!(matches!(s.execute("cache.purge", json!({"kind": "all"})), Err(EngineError::Disabled(..))));
    assert!(s.is_enabled("cache.setLimits"));
}

#[test]
fn status_answers_with_every_kind() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let mut r = rig("cmd-status");
    assert!(r.s.is_enabled("cache.purge") && r.s.is_enabled("cache.openFolder"));
    let j = r.s.execute_checked("cache.status", json!({})).unwrap();
    assert_eq!(j["available"], true);
    assert_eq!(j["kinds"].as_array().unwrap().len(), 13);
    assert_eq!(j["kinds"][4]["id"], "depth");
    assert_eq!(j["kinds"][4]["entries"], 2);
    assert_eq!(j["limitBytes"], 30u64 * GIB);
}

#[test]
fn set_limits_writes_the_pref_and_cache_json() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let mut r = rig("cmd-limits");
    let store = r.s.config.clone().unwrap();
    store.write("cache.json", r#"{"version": 1, "floorsGb": {"hologram": 2, "flow": 1}, "later": {"a": 1}}"#).unwrap();
    let out = r.s.execute_checked("cache.setLimits", json!({"totalGb": 12.4, "floors": {"depth": 3.5, "flow": null}})).unwrap();
    assert_eq!(out["totalGb"], 12);
    assert_eq!(out["floorsGb"]["depth"], 3.5);
    assert_eq!(out["floorsGb"]["flow"], 4.0, "null puts a floor back to its default");
    assert_eq!(r.s.prefs.disk.disk_cache_max_gb, 12);
    let file: Value = serde_json::from_str(&store.read("cache.json").unwrap()).unwrap();
    assert_eq!(file["floorsGb"]["depth"], 3.5);
    assert!(file["floorsGb"].get("flow").is_none());
    assert_eq!(file["floorsGb"]["hologram"], 2.0, "a kind this build does not know is kept");
    assert_eq!(file["later"]["a"], 1, "so is any other key");
    r.sync();
    let st = status(&r.s).unwrap();
    assert_eq!(st.limit, 12 * GIB);
    assert_eq!(st.kinds.iter().find(|k| k.kind == Kind::Depth).unwrap().floor_bytes, GIB * 7 / 2);
    // Each part on its own leaves the other alone.
    r.s.execute_checked("cache.setLimits", json!({"totalGb": 7})).unwrap();
    assert_eq!(r.s.prefs.disk.disk_cache_max_gb, 7);
    let file: Value = serde_json::from_str(&store.read("cache.json").unwrap()).unwrap();
    assert_eq!(file["floorsGb"]["depth"], 3.5);
    r.s.execute_checked("cache.setLimits", json!({"floors": {"thumbs": 0}})).unwrap();
    assert_eq!(r.s.prefs.disk.disk_cache_max_gb, 7);
    r.sync();
    let st = status(&r.s).unwrap();
    assert_eq!(st.kinds.iter().find(|k| k.kind == Kind::Thumbs).unwrap().floor_bytes, 0);
    assert_eq!(st.limit, 7 * GIB);
}

#[test]
fn set_limits_checks_everything_before_writing() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let mut r = rig("cmd-reject");
    let store = r.s.config.clone().unwrap();
    store.write("cache.json", r#"{"floorsGb": {"depth": 1}}"#).unwrap();
    let pref = r.s.prefs.disk.disk_cache_max_gb;
    let text = store.read("cache.json");
    for bad in [
        json!({"totalGb": 0}),
        json!({"totalGb": 0.4}),
        json!({"totalGb": 100_001}),
        json!({"totalGb": "big"}),
        json!({"totalGb": 9, "floors": {"depth": -1}}),
        json!({"floors": {"depth": "x"}}),
        json!({"floors": {"hologram": 1}}),
        json!({"floors": {"all": 1}}),
        json!({"floors": [1]}),
        json!({"totalGb": 9, "floors": {"depth": 2, "flow": -0.5}}),
    ] {
        assert!(r.s.execute_checked("cache.setLimits", bad.clone()).is_err(), "{bad}");
        assert_eq!(r.s.prefs.disk.disk_cache_max_gb, pref, "{bad}");
        assert_eq!(store.read("cache.json"), text, "{bad}");
    }
    let e = r.s.execute_checked("cache.setLimits", json!({"floors": {"hologram": 1}})).unwrap_err().to_string();
    assert!(e.contains("depth") && e.contains("cutoutMasks"), "the error lists the ids: {e}");
}

#[test]
fn a_corrupt_cache_json_reads_as_defaults_and_is_rewritten() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let mut r = rig("cmd-corrupt");
    let store = r.s.config.clone().unwrap();
    store.write("cache.json", "{ not json").unwrap();
    r.s.prefs_changed();
    r.sync();
    let st = status(&r.s).unwrap();
    assert!(st.warning.as_deref().is_some_and(|w| w.contains("cache.json")), "{:?}", st.warning);
    for k in &st.kinds {
        assert_eq!(k.floor_bytes, k.kind.info().default_floor, "{:?}", k.kind);
    }
    assert_eq!(r.s.execute("cache.status", json!({})).unwrap()["warning"], st.warning.clone().map_or(Value::Null, Value::from));
    // Setting a floor writes a valid file, and the warning goes.
    r.s.execute_checked("cache.setLimits", json!({"floors": {"upscale": 1}})).unwrap();
    let file: Value = serde_json::from_str(&store.read("cache.json").unwrap()).unwrap();
    assert_eq!(file["floorsGb"]["upscale"], 1.0);
    r.sync();
    let st = status(&r.s).unwrap();
    assert_eq!(st.warning, None);
    assert_eq!(st.kinds.iter().find(|k| k.kind == Kind::Upscale).unwrap().floor_bytes, GIB);
}

#[test]
fn open_folder_emits_the_kinds_folder() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let mut r = rig("cmd-open");
    r.s.drain_events();
    let out = r.s.execute_checked("cache.openFolder", json!({"kind": "depth"})).unwrap();
    let folder: PathBuf = r.cache_folder().join("ai").join("depth");
    assert_eq!(out["folder"], json!(folder.to_string_lossy()));
    assert!(folder.is_dir());
    assert!(r.s.drain_events().contains(&Event::OpenUrl(file_url(&folder.to_string_lossy()))));
    // A kind nothing has written yet gets its folder made.
    let flow = r.cache_folder().join("ai").join("flow");
    assert!(!flow.exists());
    r.s.execute_checked("cache.openFolder", json!({"kind": "flow"})).unwrap();
    assert!(flow.is_dir());
    // An adapter kind opens wherever its setting points.
    let out = r.s.execute_checked("cache.openFolder", json!({"kind": "render"})).unwrap();
    assert_eq!(out["folder"], json!(r.s.disk_cache.as_ref().unwrap().folder().to_string_lossy()));
    r.s.drain_events();
    for bad in [json!({}), json!({"kind": "all"}), json!({"kind": "hologram"}), json!({"kind": 3})] {
        assert!(r.s.execute_checked("cache.openFolder", bad.clone()).is_err(), "{bad}");
    }
    assert!(r.s.drain_events().iter().all(|e| !matches!(e, Event::OpenUrl(_))));
}

#[test]
fn purge_by_kind_and_all_through_the_command() {
    let mut r = rig("cmd-purge");
    r.s.drain_events();
    let out = r.s.execute_checked("cache.purge", json!({"kind": "depth"})).unwrap();
    assert!(out["purged"]["depth"].as_u64().unwrap() >= 2 * 4096, "{out}");
    assert_eq!(out["total"], out["purged"]["depth"]);
    assert!(out["purged"].get("thumbs").is_none());
    assert_eq!(r.thumbs.usage().entries, 2);
    let t = toasts(&mut r.s);
    assert!(t.len() == 1 && t[0].starts_with("Purged Depth maps: ") && t[0].ends_with("(rebuilt when needed)"), "{t:?}");
    // `all` (also the default) takes the other kinds and the render cache.
    let dc = r.s.disk_cache.clone().unwrap();
    dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
    let out = r.s.execute_checked("cache.purge", json!({"kind": "all"})).unwrap();
    assert!(out["purged"]["thumbs"].as_u64().unwrap() >= 2 * 2048, "{out}");
    assert!(out["purged"].get("render").is_some());
    assert_eq!((r.thumbs.usage().entries, dc.stats().entries), (0, 0));
    let t = toasts(&mut r.s);
    assert!(t.len() == 1 && t[0].starts_with("Purged all caches: ") && t[0].ends_with("(rebuilt when needed)"), "{t:?}");
    r.s.execute_checked("cache.purge", json!({})).unwrap();
    let t = toasts(&mut r.s);
    assert!(t.len() == 1 && t[0].starts_with("Purged AI caches: "), "the default is the AI caches: {t:?}");
    let e = r.s.execute_checked("cache.purge", json!({"kind": "hologram"})).unwrap_err().to_string();
    assert!(e.contains("hologram") && e.contains("conformedAudio"), "{e}");
}

#[test]
fn edit_purge_disk_clears_the_ai_kinds() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    for what in ["all", "memoryAndDisk", "disk"] {
        let mut r = rig(&format!("edit-purge-{what}"));
        r.s.execute("edit.purge", json!({"what": what})).unwrap();
        assert_eq!(r.depth.usage().entries + r.thumbs.usage().entries, 0, "{what}");
    }
    for what in ["memory", "image", "snapshot", "3d"] {
        let mut r = rig(&format!("edit-purge-{what}"));
        r.s.execute("edit.purge", json!({"what": what})).unwrap();
        assert_eq!((r.depth.usage().entries, r.thumbs.usage().entries), (2, 2), "{what}");
    }
}

/// `keepDepth` (what the automation bridge adds while file access is
/// confined): the purges of every kind leave the depth maps and take the rest; the depth kind by
/// name is refused.
#[test]
fn purges_that_keep_depth_leave_the_depth_maps() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    for p in [json!({"keepDepth": true}), json!({"kind": "all", "keepDepth": true})] {
        let mut r = rig("keep-depth-cache");
        let out = r.s.execute_checked("cache.purge", p.clone()).unwrap();
        assert_eq!((r.depth.usage().entries, r.thumbs.usage().entries), (2, 0), "{p}");
        assert!(out["purged"].get("depth").is_none() && out["keptDepth"] == json!(true), "{out}");
    }
    let mut r = rig("keep-depth-by-name");
    assert!(r.s.execute_checked("cache.purge", json!({"kind": "depth", "keepDepth": true})).is_err());
    assert_eq!(r.depth.usage().entries, 2);
    for what in ["all", "memoryAndDisk", "disk"] {
        let mut r = rig(&format!("keep-depth-edit-{what}"));
        let out = r.s.execute_checked("edit.purge", json!({"what": what, "keepDepth": true})).unwrap();
        assert_eq!((r.depth.usage().entries, r.thumbs.usage().entries), (2, 0), "{what}");
        assert_eq!(out["keptDepth"], json!(true));
    }
    // Without it, as before.
    let mut r = rig("keep-depth-off");
    r.s.execute_checked("edit.purge", json!({"keepDepth": false})).unwrap();
    assert_eq!(r.depth.usage().entries, 0);
}

#[test]
fn edit_purge_disk_drops_stored_segmentations() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    // Roto Brush / Object Matte segmentations live in the render disk cache.
    let mut r = rig("edit-purge-seg");
    let dc = r.s.disk_cache.clone().unwrap();
    let seg = FrameSeg { w: 7, h: 5, matte: vec![1; 35], refine: vec![0; 35], ..Default::default() };
    dc.put_seg(42, 1.0, &seg);
    dc.flush();
    assert_eq!(dc.get_seg(42, 1.0), Some(seg));
    r.s.execute("edit.purge", json!({"what": "memory"})).unwrap();
    assert!(dc.get_seg(42, 1.0).is_some(), "a memory purge leaves the disk cache");
    r.s.execute("edit.purge", json!({"what": "disk"})).unwrap();
    assert!(dc.get_seg(42, 1.0).is_none());
}

#[test]
fn edit_purge_never_touches_project_assets() {
    crate::tests::roto::hold_roto_cache_test_lock();
    let t = TempDir::new("cmd-assets");
    let root = t.path();
    let cache = root.join("Disk Cache");
    let depth = Arc::new(FileStore::open(&cache, Kind::Depth).unwrap());
    depth.wait_indexed();
    // Scratch of a job that is running: not a cache file while it lives.
    let live = JobScratch::create_in(&cache, "live-job").unwrap();
    std::fs::write(live.path().join("frame.bin"), b"scratch").unwrap();
    let jobs = JobsStore::open(&cache);
    let jobs_dir = jobs.dir();
    let _b = test_budgeter(vec![Managed::file_store(depth.clone()), Managed::new(Arc::new(jobs), jobs_dir)], opts(roomy()));
    // Project assets next to the cache folders (and decoys with cache extensions among them).
    let assets = [
        touch(&root.join("Depth").join("shot_Depth_1").join("0001.png")),
        touch(&root.join("Depth").join("shot_Depth_1").join("0123456789abcdef_48000.ecaf")),
        touch(&root.join("effectcraft-depth").join("x_Depth_1").join("0001.png")),
        touch(&root.join("effectcraft-tts").join("take.wav")),
        touch(&root.join("effectcraft-tts").join("take.json")),
        touch(&root.join("effectcraft-fill").join("layer_Fill_1").join("0001.png")),
        touch(&root.join("project.ecproj")),
        touch(&root.join("notes.json")),
        touch(&root.join("0123456789abcdef_48000.ecaf")),
        touch(&root.join("Conformed Audio").join("keep").join("0123456789abcdef_48000.ecaf")),
        touch(&root.join("Conformed Audio").join("readme.txt")),
        touch(&root.join("Media Cache").join("other.ecpk")),
        touch(&root.join("config").join("prefs.json")),
    ];
    let mut s = session(root);
    s.path = Some(root.join("project.ecproj").to_string_lossy().into_owned());
    s.prefs_changed();
    let dc = s.disk_cache.clone().unwrap();
    for (command, params) in [("edit.purge", json!({"what": "all"})), ("edit.purge", json!({"what": "disk"})), ("cache.purge", json!({"kind": "all"}))] {
        // Fill every cache again.
        let caches = [
            touch(&root.join("Conformed Audio").join("fedcba9876543210_48000.ecaf")),
            touch(&root.join("Media Cache").join("Peaks").join("fedcba9876543210_200.ecpk")),
            touch(&root.join("config").join("transcripts").join("clip.json")),
        ];
        assert!(matches!(depth.put(Key(7), Codec::RAW, b"depth"), Stored::Written(_)));
        dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
        s.execute(command, params.clone()).unwrap();
        for a in &assets {
            assert!(a.exists(), "{command} {params} deleted {}", a.display());
        }
        assert!(live.path().join("frame.bin").exists(), "{command} {params} deleted a running job's scratch");
        for c in &caches {
            assert!(!c.exists(), "{command} {params} kept {}", c.display());
        }
        assert!(!depth.contains(Key(7)), "{command} {params}");
        assert_eq!(dc.stats().entries, 0, "{command} {params}");
    }
}

/// Edit ▸ Purge's memory purges drop Flow Retime's cels (the 256 MB RAM
/// tier of Show ▸ Lines / Segments): the next request computes again.
#[test]
fn edit_purge_memory_drops_the_flow_cels() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    use effectcraft_effects::flow_lib::PairId;
    use effectcraft_effects::flow_retime::classic::PairFrames;
    use effectcraft_raster::Image;
    struct Frames(Arc<Image>);
    impl PairFrames for Frames {
        fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
            (PairId { source: 0x1250_7e57, a: a as u64, b: b as u64, disk: false }, Some((self.0.width, self.0.height)))
        }
        fn pixels(&self, _: i64) -> Option<Arc<Image>> {
            Some(self.0.clone())
        }
    }
    use effectcraft_effects::flow_cels::{CelOpts, cel, computed};
    let f = Frames(Arc::new(Image::filled(32, 24, [0.8, 0.7, 0.6, 1.0])));
    let o = CelOpts::default();
    let mut r = rig("edit-purge-cels");
    assert!(cel(&f, 1, &o).is_some());
    let n = computed();
    r.s.execute("edit.purge", json!({"what": "memory"})).unwrap();
    assert!(cel(&f, 1, &o).is_some());
    assert_eq!(computed(), n + 1, "computed again after the purge");
}

/// Purge ▸ AI Caches (all, or the flow kind) drops the flow library's RAM tier as
/// well as its disk tier.
#[test]
fn cache_purge_drops_the_flows_in_ram() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    use effectcraft_effects::flow_lib::{Backend, Field, FlowReq, PairFlow, Quality, insert, lookup, pair_key};
    let mut r = rig("cmd-purge-flows");
    let req = FlowReq::new(Quality::Good, None);
    for (n, kind) in [(1u64, "flow"), (2, "all")] {
        let key = pair_key(0x2090_7e57, n, n + 1, &req, Backend::Cpu);
        insert(key, PairFlow { field: Field::zero(4, 4), dissimilarity: 0.0 }, false);
        r.s.execute_checked("cache.purge", json!({"kind": kind})).unwrap();
        assert!(lookup(key, false).is_none(), "{kind}: the flow in RAM survived the purge");
    }
}

/// `cache.status` says when the render cache trims (AI Engine ▸ Storage shows
/// "Trimming…" on its row), and so does `cache.diskStats`.
#[test]
fn status_says_when_the_render_cache_trims() {
    let mut r = rig("cmd-trim");
    let dc = r.s.disk_cache.clone().unwrap();
    let trimming = |s: &mut Session| {
        let j = s.execute_checked("cache.status", json!({})).unwrap();
        j["kinds"].as_array().unwrap().iter().find(|k| k["id"] == "render").unwrap()["trimming"].clone()
    };
    assert_eq!(trimming(&mut r.s), json!(false));
    for k in 0..1000u128 {
        dc.put_frame_now(k, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
    }
    dc.set_max_bytes(1);
    // 1000 entries go 64 at a time, 20 ms apart: it still trims right after.
    assert_eq!(trimming(&mut r.s), json!(true));
    assert_eq!(r.s.execute_checked("cache.diskStats", json!({})).unwrap()["trimming"], json!(true));
    dc.flush();
    assert_eq!(trimming(&mut r.s), json!(false));
    assert_eq!(r.s.execute_checked("cache.diskStats", json!({})).unwrap()["trimming"], json!(false));
}

/// Edit ▸ Purge ▸ AI Caches... (the menu's own parameters, and the command's
/// default) takes only the AI caches: the render cache, conformed audio and waveform peaks stay
/// (a purge took 87.5 GB of render cache with them). `dryRun` lists what would go and
/// deletes nothing.
#[test]
fn ai_caches_purge_only_the_ai_kinds_and_dry_run_deletes_nothing() {
    let entries = crate::menus::entries();
    let menu = entries.iter().map(|(_, e)| e).find(|e| e.command == "cache.purge").expect("Edit > Purge > AI Caches...");
    let mut r = rig("cmd-purge-ai");
    let root = r.t.path().to_path_buf();
    let dc = r.s.disk_cache.clone().unwrap();
    dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
    let audio = touch(&root.join("Conformed Audio").join("fedcba9876543210_48000.ecaf"));
    let peaks = touch(&root.join("Media Cache").join("Peaks").join("fedcba9876543210_200.ecpk"));
    let transcript = touch(&root.join("config").join("transcripts").join("clip.json"));
    r.sync();
    // The dry run: what goes, what stays, nothing deleted.
    let dry = r.s.execute_checked("cache.purge", json!({"kind": "ai", "dryRun": true})).unwrap();
    assert_eq!(dry["dryRun"], true);
    let ids: Vec<&str> = dry["kinds"].as_array().unwrap().iter().filter_map(|k| k["id"].as_str()).collect();
    assert!(ids.contains(&"depth") && ids.contains(&"thumbs") && ids.contains(&"transcripts"), "{dry}");
    for kept in ["render", "conformedAudio", "peaks"] {
        assert!(!ids.contains(&kept), "{kept}: {dry}");
        assert!(dry["kept"].as_array().unwrap().contains(&json!(kept)), "{kept}: {dry}");
    }
    assert!(dry["total"].as_u64().unwrap() >= 2 * 4096 + 2 * 2048, "{dry}");
    assert_eq!((r.depth.usage().entries, r.thumbs.usage().entries, dc.stats().entries), (2, 2, 1), "a dry run deletes nothing");
    assert!(audio.exists() && peaks.exists() && transcript.exists());
    let all = r.s.execute_checked("cache.purge", json!({"kind": "all", "dryRun": true})).unwrap();
    assert!(all["kept"].as_array().unwrap().is_empty() && all["kinds"].as_array().unwrap().len() == 13, "{all}");
    // The menu entry purges the AI kinds and nothing else.
    r.s.drain_events();
    let out = r.s.execute_checked("cache.purge", menu.params.clone()).unwrap();
    assert_eq!((r.depth.usage().entries, r.thumbs.usage().entries), (0, 0), "{out}");
    assert!(!transcript.exists(), "transcripts are an AI cache");
    assert_eq!(dc.stats().entries, 1, "the render cache stays: {out}");
    assert!(audio.exists() && peaks.exists(), "conformed audio and peaks stay: {out}");
    assert!(out["purged"].get("render").is_none() && out["purged"].get("conformedAudio").is_none(), "{out}");
    assert_eq!(out["totalText"], json!(super::human(out["total"].as_u64().unwrap())));
}
