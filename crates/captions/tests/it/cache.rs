//! The transcript cache name carries the precision when it isn't bf16, and a
//! write takes it from the recognition's own `engine` (the worker that ran it).

use effectcraft_captions::cache::{cache_name, write_cache};
use effectcraft_captions::plan::Need;
use effectcraft_captions::speech::Request;
use effectcraft_project::Footage;
use effectcraft_project::captions::Transcript;

fn footage(path: &str) -> Footage {
    Footage { path: path.into(), ..Footage::default() }
}

fn req(precision: &str, translate: bool) -> Request {
    Request { model: "large-v3-turbo".into(), align: true, translate, precision: precision.into(), ..Request::default() }
}

/// The name earlier versions used for bf16 (a missing file reads as size 0, time 0): unchanged; f16 and
/// f32 get names of their own, also with the translate task.
#[test]
fn only_a_precision_that_isnt_bf16_moves_the_name() {
    let f = footage("C:/nowhere/clip-3424.wav");
    assert_eq!(cache_name(&f, 0, &req("", false)), "9829748881daa692-0-0-t0-large-v3-turbo-auto-3cb152a5.json");
    let names: Vec<String> =
        [("", false), ("f16", false), ("f32", false), ("", true), ("f16", true)].iter().map(|(p, t)| cache_name(&f, 0, &req(p, *t))).collect();
    for (i, a) in names.iter().enumerate() {
        for b in names.iter().skip(i + 1) {
            assert_ne!(a, b);
        }
    }
}

/// A write is named by the precision its words were recognised at (the `engine`'s word), not by
/// the request's guess: f16 words never land under the bf16 name.
#[test]
fn a_write_takes_the_precision_from_the_recognition() {
    let dir = std::env::temp_dir().join(format!("ec-3424-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let need = Need { item: Default::default(), footage: footage("C:/nowhere/clip-3424b.wav"), track: 0, spans: vec![] };
    let t = |engine: &str| Transcript { engine: engine.into(), ..Transcript::default() };
    write_cache(Some(&dir), &need, &req("", false), &t("whisper large-v3-turbo accurate f16 + mms-fa"));
    assert!(dir.join(cache_name(&need.footage, 0, &req("f16", false))).is_file());
    assert!(!dir.join(cache_name(&need.footage, 0, &req("", false))).exists());
    // A bf16 recognition under a stale f16 guess goes to the bf16 name.
    write_cache(Some(&dir), &need, &req("f16", false), &t("whisper large-v3-turbo accurate"));
    assert!(dir.join(cache_name(&need.footage, 0, &req("", false))).is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cache write cut short (a crash, a kill, a full disk: here an injected writer
/// error after half the bytes) leaves the old cache file whole, with its words, and no temp file;
/// the next write of the same file merges into it.
#[test]
fn a_cut_cache_write_keeps_the_old_words() {
    use effectcraft_captions::cache::write_cache_with;
    use effectcraft_project::captions::Word;
    use effectcraft_time::Tick;
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ec-9130-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let need = Need { item: Default::default(), footage: footage("C:/nowhere/clip-9130.wav"), track: 0, spans: vec![] };
    let s = Tick::from_seconds_f64;
    let words = |w: &[(&str, f64)]| Transcript {
        words: w.iter().map(|(t, a)| Word::new(t, s(*a), s(*a + 0.5))).collect(),
        covered: vec![(s(w[0].1), s(w[w.len() - 1].1 + 0.5))],
        ..Transcript::default()
    };
    let read = || -> Transcript {
        let path = dir.join(cache_name(&need.footage, 0, &req("", false)));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    write_cache(Some(&dir), &need, &req("", false), &words(&[("Hello", 0.0), ("there", 0.5)]));
    assert_eq!(read().words.len(), 2);
    write_cache_with(Some(&dir), &need, &req("", false), &words(&[("general", 2.0), ("Kenobi", 2.5)]), |f, data| {
        f.write_all(&data[..data.len() / 2])?;
        Err(std::io::Error::other("cut"))
    });
    let kept = read();
    assert_eq!(kept.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["Hello", "there"]);
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    assert_eq!(names.len(), 1, "{names:?}");
    write_cache(Some(&dir), &need, &req("", false), &words(&[("general", 2.0), ("Kenobi", 2.5)]));
    assert_eq!(read().words.len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A write prunes the temp files that cut writes of the file's earlier
/// versions left, and keeps the current version's (a live writer may own it) and other files'.
#[test]
fn a_write_prunes_an_earlier_versions_leftover_temp_files() {
    let dir = std::env::temp_dir().join(format!("ec-9130-prune-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let stale = ["00aa-100-5-t0-base-en-0000beef.json.tmp-77-0", "00aa-100-5-t0-base-en-0000beef.json"];
    let keep = ["00aa-200-9-t0-base-en-0000beef.json.tmp-77-1", "00bb-100-5-t0-base-en-0000beef.json.tmp-77-2", "00aa-100-5-notes.tmp-1"];
    for n in stale.iter().chain(&keep) {
        std::fs::write(dir.join(n), "{").unwrap();
    }
    effectcraft_captions::cache::prune_cache(&dir, "00aa-200-9-t0-base-en-0000beef.json");
    for n in stale {
        assert!(!dir.join(n).exists(), "{n} is stale");
    }
    for n in keep {
        assert!(dir.join(n).exists(), "{n} stays");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
