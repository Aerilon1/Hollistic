//! `footage.paths {comp}` lists only the files `essential.exportTemplate` of that
//! composition embeds (the footage its dependency walk reaches, data footage left out).

use effectcraft_color::Label;
use effectcraft_engine::Session;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use serde_json::{Value, json};

fn footage(s: &mut Session, name: &str, path: &str, f: impl FnOnce(&mut Footage)) -> ItemId {
    s.edit("add", None, |p, _| {
        let mut ft = Footage { path: path.into(), kind: FootageKind::Still, width: 2, height: 2, has_video: true, ..Default::default() };
        f(&mut ft);
        Ok(p.add_item(name, Label::Aqua, None, ItemKind::Footage(ft)))
    })
    .unwrap()
}

fn comp(s: &mut Session, name: &str) -> ItemId {
    s.execute("comp.new", json!({"name": name, "width": 64, "height": 64, "frameRate": 24, "duration": 2})).unwrap();
    s.active_comp_id().unwrap()
}

fn paths(s: &mut Session, p: Value) -> Result<Vec<String>, String> {
    let r = s.execute("footage.paths", p).map_err(|e| e.to_string())?;
    let mut v: Vec<String> = r["paths"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    v.sort();
    Ok(v)
}

#[test]
fn footage_paths_with_a_comp_lists_only_what_its_template_embeds() {
    let mut s = Session::default();
    let used = footage(&mut s, "used", "C:/in/used.png", |_| {});
    let unused = footage(&mut s, "unused", "D:/elsewhere/unused.png", |_| {});
    let nested_clip = footage(&mut s, "nested", "C:/in/nested.png", |_| {});
    let seq = footage(&mut s, "seq", "C:/in/seq_0001.png", |f| {
        f.kind = FootageKind::Sequence;
        f.sequence = vec!["C:/in/seq_0001.png".into(), "C:/in/seq_0002.png".into()];
    });
    let data = footage(&mut s, "data", "C:/in/data.json", |f| f.data = Some("{}".into()));
    let inner = comp(&mut s, "Inner");
    let outer = comp(&mut s, "Outer");
    let other = comp(&mut s, "Other");
    for (c, item) in [(inner, nested_clip), (outer, used), (outer, seq), (outer, data), (outer, inner), (other, unused)] {
        s.execute("layer.addItem", json!({"comp": c.0, "item": item.0, "time": 0})).unwrap();
    }

    // Without a comp (or a null one): every footage file, as Collect Files copies them.
    let all = vec![
        "C:/in/data.json".to_string(),
        "C:/in/nested.png".into(),
        "C:/in/seq_0001.png".into(),
        "C:/in/seq_0002.png".into(),
        "C:/in/used.png".into(),
        "D:/elsewhere/unused.png".into(),
    ];
    assert_eq!(paths(&mut s, json!({})).unwrap(), all);
    assert_eq!(paths(&mut s, json!({"comp": null})).unwrap(), all);

    // With a comp: its footage and its nested comps' footage; not data footage, not other comps'.
    let want = vec!["C:/in/nested.png".to_string(), "C:/in/seq_0001.png".into(), "C:/in/seq_0002.png".into(), "C:/in/used.png".into()];
    assert_eq!(paths(&mut s, json!({"comp": outer.0})).unwrap(), want);
    assert_eq!(paths(&mut s, json!({"comp": "Outer"})).unwrap(), want);
    assert_eq!(paths(&mut s, json!({"comp": inner.0})).unwrap(), vec!["C:/in/nested.png".to_string()]);
    assert_eq!(paths(&mut s, json!({"comp": other.0})).unwrap(), vec!["D:/elsewhere/unused.png".to_string()]);
}

/// A `comp` that names nothing is an error: never a fall back to the whole list.
#[test]
fn footage_paths_with_an_unknown_comp_fails() {
    let mut s = Session::default();
    footage(&mut s, "a", "C:/in/a.png", |_| {});
    comp(&mut s, "Main");
    for bad in [json!({"comp": 999_999}), json!({"comp": "No Such Comp"})] {
        assert!(paths(&mut s, bad.clone()).is_err(), "{bad}");
    }
}
