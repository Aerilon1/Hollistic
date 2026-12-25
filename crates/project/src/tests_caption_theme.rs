//! Caption themes: the model, the migration from tracks saved before themes, and
//! the `Style` / `QuoteStyle` views the commands speak.

use std::sync::Arc;

use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use crate::caption_theme::*;
use crate::captions::{AnimPreset, Animation, CaptionTrack, Captions, Highlight, Mode, QuoteMark, QuoteStyle, SourceKey, Style};
use crate::{Comp, ItemId, ItemKind, Project};

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A theme with every part away from its default.
fn busy_theme() -> CaptionTheme {
    CaptionTheme {
        name: "Busy".into(),
        text: ThemeText {
            font: "Bahnschrift".into(),
            font_style: "Light".into(),
            variations: vec![("wght".into(), 300.0), ("wdth".into(), 75.0)],
            size: 0.061,
            case: Case::Lower,
            tracking: 25.0,
            leading: 1.3,
            align: Align::Left,
            hide_quote_marks: true,
            small_caps: true,
        },
        fill: Fill::Gradient {
            stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (0.4, [0.1, 0.2, 0.3, 0.5]), (1.0, [0.0, 0.0, 1.0, 1.0])],
            angle: 33.5,
            span: GradientSpan::Word,
        },
        stroke: Stroke { colour: [0.2, 0.2, 0.2, 1.0], width: 0.007, over: true },
        shadow: Shadow { on: false, colour: [0.1, 0.0, 0.3, 1.0], opacity: 40.0, angle: 90.0, distance: 0.08, softness: 0.2 },
        glow: Glow { on: true, colour: [0.0, 1.0, 0.5, 1.0], size: 0.4, opacity: 60.0 },
        background: Background { kind: BoxKind::Lines, colour: [0.1, 0.1, 0.4, 1.0], opacity: 70.0, padding: 0.3, radius: 0.2, offset: [0.05, -0.1] },
        active: ActiveWord { kind: ActiveKind::Karaoke, colour: [0.9, 0.1, 0.1, 1.0], scale: 120.0, motion: Some(Motion::Shake), tint: false },
        // Read only now (`animation.past` is the past words' look).
        past: WordLook::default(),
        future: WordLook { opacity: 0.3, colour: None },
        emphasis: Emphasis {
            colour: Some([1.0, 1.0, 0.0, 1.0]),
            scale: 110.0,
            weight: Some("Black".into()),
            background: Some(Background { kind: BoxKind::Word, colour: [1.0, 0.8, 0.0, 1.0], ..Background::default() }),
        },
        animation: ThemeAnimation {
            page: Animation { preset: AnimPreset::SlideUp, in_frames: 7, out_frames: 2, word_pop: true, pop_amount: 9, word_pop_amount: 11 },
            page_in: PageAnim { kind: PageKind::Bounce, frames: 9, ease: Ease::Back },
            page_out: PageAnim { kind: PageKind::WordsOut, frames: 6, ease: Ease::InOut },
            past: PastWords { kind: PastKind::Colour, amount: 70.0, colour: Some([0.4, 0.4, 0.4, 1.0]), frames: 2 },
            idle: Idle { kind: IdleKind::Pulse, amount: 4.0, speed: 1.5 },
            reveal: Some(Reveal { rise: 0.6, frames: 5 }),
            word_in: Some(WordIn { kind: WordKind::ScaleBounce, frames: 6, ease: Ease::Back, amount: 25.0, future: FutureWords::Dimmed }),
            character: CharAnim { kind: CharKind::ScrambleIn, frames: 3 },
            transition: Transition { kind: TransitionKind::Flow, frames: 9, ease: Ease::InOut },
        },
        layout: LayoutOverrides {
            lines: Some(4),
            words_per_page: Some(6),
            max_duration: Some(8.5),
            linger: Some(0.25),
            placement: Some(crate::captions::Placement::for_comp(1080, 1920)),
        },
        library_id: Some("neon".into()),
        modified: true,
    }
}

#[test]
fn theme_json_round_trip() {
    for theme in [busy_theme(), CaptionTheme::default(), CaptionTheme::from_quote(&QuoteStyle::default(), &Style::default(), Animation::default())] {
        let s = serde_json::to_string(&theme).unwrap();
        let back: CaptionTheme = serde_json::from_str(&s).unwrap();
        assert_eq!(back, theme);
        assert_eq!(serde_json::to_string(&back).unwrap(), s, "written the same again");
    }
    // Every part is optional: an empty object is the default look.
    let empty: CaptionTheme = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, CaptionTheme::default());
}

/// Files name the variants: new ones go at the end and none is renamed (a later step adds Glow / Bounce
/// to `ActiveKind`, Box / Underline).
#[test]
fn theme_enums_are_append_only() {
    fn names<T: serde::Serialize>(v: &[T]) -> Vec<String> {
        v.iter().map(|x| serde_json::to_value(x).unwrap().as_str().unwrap_or_default().to_string()).collect()
    }
    // Each list must name every variant: a variant added later fails these matches.
    let case = |c: Case| match c {
        Case::AsSpoken | Case::Upper | Case::Lower | Case::Sentence => (),
    };
    let align = |a: Align| match a {
        Align::Left | Align::Centre | Align::Right => (),
    };
    let span = |s: GradientSpan| match s {
        GradientSpan::Page | GradientSpan::Line | GradientSpan::Word => (),
    };
    let kind = |k: ActiveKind| match k {
        ActiveKind::None
        | ActiveKind::Colour
        | ActiveKind::Karaoke
        | ActiveKind::Supersize
        | ActiveKind::Glow
        | ActiveKind::Bounce
        | ActiveKind::Shake
        | ActiveKind::Box
        | ActiveKind::Underline => (),
    };
    let rule = |r: RuleKind| match r {
        RuleKind::QuotedSpeech | RuleKind::Emphasis | RuleKind::Speaker(_) => (),
    };
    let (cases, aligns, spans, kinds, rules) = (
        [Case::AsSpoken, Case::Upper, Case::Lower, Case::Sentence],
        [Align::Left, Align::Centre, Align::Right],
        [GradientSpan::Page, GradientSpan::Line, GradientSpan::Word],
        ActiveKind::ALL,
        [RuleKind::QuotedSpeech, RuleKind::Emphasis],
    );
    cases.iter().for_each(|c| case(*c));
    aligns.iter().for_each(|a| align(*a));
    spans.iter().for_each(|s| span(*s));
    kinds.iter().for_each(|k| kind(*k));
    rules.iter().for_each(|r| rule(*r));
    assert_eq!(names(&cases), ["asSpoken", "upper", "lower", "sentence"]);
    assert_eq!(names(&aligns), ["left", "centre", "right"]);
    assert_eq!(names(&spans), ["page", "line", "word"]);
    assert_eq!(names(&kinds), ["none", "colour", "karaoke", "supersize", "glow", "bounce", "shake", "box", "underline"]);
    assert!(ActiveKind::ALL.iter().all(|k| ActiveKind::from_id(k.id()) == Some(*k) && names(&[*k]) == [k.id()]));
    assert_eq!(names(&rules), ["quotedSpeech", "emphasis"]);
    // A speaker rule carries the speaker's id (Copy), appended after the others.
    assert_eq!(serde_json::to_value(RuleKind::Speaker(2)).unwrap(), json!({"speaker": 2}));
    assert_eq!(serde_json::from_value::<RuleKind>(json!({"speaker": 2})).unwrap(), RuleKind::Speaker(2));
    assert_eq!(serde_json::from_value::<RuleKind>(json!("quotedSpeech")).unwrap(), RuleKind::QuotedSpeech);
    assert_eq!(serde_json::to_value(Fill::Solid([1.0; 4])).unwrap(), json!({"solid": [1.0, 1.0, 1.0, 1.0]}));
    assert_eq!(serde_json::to_value(ThemeRef::Track).unwrap(), json!("track"));
    assert_eq!(serde_json::to_value(ThemeRef::Id("x".into())).unwrap(), json!({"id": "x"}));
}

/// An old track: every field of its style, animation and quote look away from the defaults.
fn old_track() -> serde_json::Value {
    let src = SourceKey::Footage { item: ItemId(4), track: 0 };
    json!({
        "id": 3,
        "name": "Talk",
        "mode": "short",
        "style": {
            "font": "Arial", "fontStyle": "Bold", "size": 0.05, "fill": [1.0, 0.9, 0.0, 1.0], "stroke": [0.1, 0.1, 0.1, 1.0],
            "strokeWidth": 0.006, "shadow": false, "uppercase": true, "tracking": 12.0, "leading": 1.2,
            "highlight": "supersize", "active": [0.0, 1.0, 0.0, 1.0], "futureAlpha": 0.6
        },
        "animation": {"preset": "pop", "inFrames": 4, "outFrames": 1, "wordPop": true, "popAmount": 7, "wordPopAmount": 9},
        "quote": {
            "auto": true, "font": "Georgia", "fontStyle": "Italic", "variations": [["wght", 500.0]], "size": 0.07, "uppercase": false,
            "tracking": 5.0, "leading": 1.1, "gradient": [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], "angle": 45.0, "shadow": false,
            "lines": 2, "rise": 0.5, "revealFrames": 6
        },
        "quotes": [
            serde_json::to_value(QuoteMark { source: src, from: t(1.0), to: t(2.0), on: true }).unwrap(),
            serde_json::to_value(QuoteMark { source: src, from: t(3.0), to: t(3.0), on: false }).unwrap()
        ]
    })
}

#[test]
fn style_and_animation_become_the_track_theme() {
    let tr: CaptionTrack = serde_json::from_value(old_track()).unwrap();
    assert_eq!((tr.id, tr.name.as_str(), tr.mode, tr.theme.as_str()), (3, "Talk", Mode::Short, TRACK));
    let th = &tr.themes[TRACK];
    assert_eq!((th.text.font.as_str(), th.text.font_style.as_str(), th.text.size), ("Arial", "Bold", 0.05));
    assert_eq!(th.fill, Fill::Solid([1.0, 0.9, 0.0, 1.0]));
    assert_eq!(th.stroke, Stroke { colour: [0.1, 0.1, 0.1, 1.0], width: 0.006, over: false });
    assert!(!th.shadow.on);
    assert_eq!((th.text.case, th.text.tracking, th.text.leading, th.text.align), (Case::Upper, 12.0, 1.2, Align::Centre));
    assert_eq!((th.active.kind, th.active.colour, th.active.scale), (ActiveKind::Supersize, [0.0, 1.0, 0.0, 1.0], 115.0));
    assert_eq!(th.future.opacity, 0.6);
    assert_eq!(th.animation.page, Animation { preset: AnimPreset::Pop, in_frames: 4, out_frames: 1, word_pop: true, pop_amount: 7, word_pop_amount: 9 });
    assert!(th.animation.reveal.is_none() && !th.text.hide_quote_marks);
    // The views give the old fields back.
    let old: Style = serde_json::from_value(old_track()["style"].clone()).unwrap();
    assert_eq!(tr.style(), old);
    assert_eq!(tr.animation(), serde_json::from_value::<Animation>(old_track()["animation"].clone()).unwrap());
}

#[test]
fn the_quote_look_becomes_quote_gradient() {
    let tr: CaptionTrack = serde_json::from_value(old_track()).unwrap();
    let q = &tr.themes[QUOTE_GRADIENT];
    assert_eq!((q.text.font.as_str(), q.text.font_style.as_str(), q.text.size), ("Georgia", "Italic", 0.07));
    assert_eq!(q.text.variations, vec![("wght".to_string(), 500.0)]);
    assert_eq!((q.text.case, q.text.tracking, q.text.leading), (Case::AsSpoken, 5.0, 1.1));
    assert!(q.text.hide_quote_marks);
    assert_eq!(q.fill, Fill::Gradient { stops: vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])], angle: 45.0, span: GradientSpan::Page });
    // No stroke (its colour is the track's, as quote documents had it).
    assert_eq!(q.stroke, Stroke { colour: [0.1, 0.1, 0.1, 1.0], width: 0.0, over: false });
    assert!(!q.shadow.on);
    assert_eq!(q.animation.reveal, Some(Reveal { rise: 0.5, frames: 6 }));
    // Quotes faded out with the track's animation; they kept the track's active word for its
    // anchor grouping.
    assert_eq!(q.animation.page, tr.animation());
    assert_eq!(q.active.kind, ActiveKind::Supersize);
    assert_eq!(q.layout, LayoutOverrides { lines: Some(2), words_per_page: None, max_duration: Some(10.0), linger: Some(0.8), placement: None });
    let old: QuoteStyle = serde_json::from_value(old_track()["quote"].clone()).unwrap();
    assert_eq!(tr.quote_style(), old);
}

#[test]
fn quote_auto_becomes_the_quoted_speech_rule_and_marks_become_theme_marks() {
    let tr: CaptionTrack = serde_json::from_value(old_track()).unwrap();
    assert_eq!(tr.auto_rules, vec![AutoRule { kind: RuleKind::QuotedSpeech, theme: Some(QUOTE_GRADIENT.into()) }]);
    let src = SourceKey::Footage { item: ItemId(4), track: 0 };
    assert_eq!(
        tr.marks,
        vec![
            ThemeMark { source: src, from: t(1.0), to: t(2.0), theme: ThemeRef::Id(QUOTE_GRADIENT.into()), scope: Scope::Words },
            ThemeMark { source: src, from: t(3.0), to: t(3.0), theme: ThemeRef::Track, scope: Scope::Words },
        ]
    );
    let old: Vec<QuoteMark> = serde_json::from_value(old_track()["quotes"].clone()).unwrap();
    assert_eq!(tr.quote_marks(), old);
    // Quotes off: no rule; the quote theme stays for marks.
    let mut v = old_track();
    v["quote"]["auto"] = json!(false);
    let off: CaptionTrack = serde_json::from_value(v).unwrap();
    assert!(off.auto_rules.is_empty() && off.themes.contains_key(QUOTE_GRADIENT));
}

/// A track saved before quote captions (no `quote`) finds no quotes, as before.
#[test]
fn an_old_file_without_quotes_gets_no_rule() {
    let tr: CaptionTrack = serde_json::from_str(r#"{"id": 1, "name": "C", "mode": "short"}"#).unwrap();
    assert!(tr.auto_rules.is_empty() && tr.marks.is_empty());
    assert!(!tr.quote_style().auto);
    // Its look is the defaults' (a partial track: `Style::default()`, as before themes).
    assert_eq!(tr.style(), Style::default());
    assert_eq!(tr.quote_style(), QuoteStyle::default());
    // A new track finds no quotes; its quote look is one rule away.
    let new = CaptionTrack::new(2, Mode::Short, 1080, 1920);
    assert!(!new.quotes_auto() && !new.quote_style().auto && new.auto_rules.is_empty());
    assert_eq!(new.quote_style(), QuoteStyle { auto: false, ..QuoteStyle::for_comp(1080, 1920) });
    assert!(new.themes.contains_key(QUOTE_GRADIENT));
}

fn project_with(track: CaptionTrack) -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(1920, 1080, FrameRate::FPS_30, t(10.0));
    comp.captions = Some(Captions { tracks: vec![track], ..Default::default() });
    let id = p.add_item("Seq", Default::default(), None, ItemKind::Comp(Arc::new(comp)));
    // A track made by hand holds an id the project never handed out; loading allocates past it
    // (`fix_track_ids`), so a file written from this project would change `next_id` in a load.
    crate::captions::fix_track_ids(&mut p);
    (p, id)
}

/// a themed track saves, loads and saves to the same bytes, in the new form only.
#[test]
fn save_load_save_is_byte_equal() {
    let mut tr = CaptionTrack::new(5, Mode::Long, 1920, 1080);
    tr.themes.insert("busy".into(), busy_theme());
    tr.marks.push(ThemeMark { source: SourceKey::Mix, from: t(1.0), to: t(2.5), theme: ThemeRef::Id("busy".into()), scope: Scope::Words });
    tr.marks.push(ThemeMark { source: SourceKey::Mix, from: t(3.0), to: t(3.0), theme: ThemeRef::Track, scope: Scope::Caption });
    // A new track has no rules, and an empty list isn't written; this one has one.
    assert!(tr.auto_rules.is_empty());
    tr.auto_rules.push(AutoRule { kind: RuleKind::QuotedSpeech, theme: Some(QUOTE_GRADIENT.into()) });
    let (p, cid) = project_with(tr.clone());
    let a = p.to_file_json().unwrap();
    let q = Project::from_json(&a).unwrap();
    assert_eq!(q.comp(cid).unwrap().captions.as_ref().unwrap().tracks[0], tr);
    let b = q.to_file_json().unwrap();
    assert_eq!(a, b);
    let track = &serde_json::to_value(&tr).unwrap();
    for key in ["style", "animation", "quote", "quotes"] {
        assert!(track.get(key).is_none(), "{key} isn't written");
    }
    for key in ["themes", "theme", "marks", "autoRules"] {
        assert!(track.get(key).is_some(), "{key} is written");
    }
}

/// A file a script wrote may name themes the track doesn't have: on load the track's theme is
/// made, and marks and rules naming missing themes fall back to the track's.
#[test]
fn missing_theme_ids_are_fixed_on_load() {
    let tr: CaptionTrack = serde_json::from_value(json!({
        "id": 1, "name": "C", "themes": {}, "theme": "mine",
        "marks": [{"source": "mix", "from": 0, "to": 0, "theme": {"id": "gone"}}],
        "autoRules": [{"kind": "quotedSpeech", "theme": "gone"}]
    }))
    .unwrap();
    // Rendering never fails on it: the default look stands in.
    assert_eq!(tr.track_theme(), &CaptionTheme::default());
    let (p, cid) = project_with(tr);
    let q = Project::from_json(&p.to_file_json().unwrap()).unwrap();
    let tr = &q.comp(cid).unwrap().captions.as_ref().unwrap().tracks[0];
    assert!(tr.themes.contains_key("mine"));
    assert_eq!(tr.marks[0].theme, ThemeRef::Track);
    assert_eq!(tr.auto_rules[0].theme, None);
    assert!(!tr.quotes_auto());
}

#[test]
fn the_views_write_into_the_themes() {
    let mut tr = CaptionTrack::new(1, Mode::Short, 1080, 1920);
    tr.themes.get_mut(TRACK).unwrap().library_id = Some("classic".into());
    let quote_before = tr.themes[QUOTE_GRADIENT].clone();
    tr.edit_style(|s| {
        s.font = "Arial".into();
        s.highlight = Highlight::Karaoke;
    });
    let th = &tr.themes[TRACK];
    assert_eq!((th.text.font.as_str(), th.active.kind), ("Arial", ActiveKind::Karaoke));
    assert!(th.modified, "a library theme edited is marked modified");
    assert_eq!(tr.themes[QUOTE_GRADIENT], quote_before, "the quote look has its own style");
    // A field the view can't show stays: a lower-case look set elsewhere.
    tr.themes.get_mut(TRACK).unwrap().text.case = Case::Lower;
    tr.edit_style(|s| s.size = 0.06);
    assert_eq!(tr.themes[TRACK].text.case, Case::Lower);
    // The animation: themes sharing the track's keep sharing it (the migrated quote look).
    tr.edit_animation(|a| a.out_frames = 9);
    assert_eq!(tr.themes[QUOTE_GRADIENT].animation.page.out_frames, 9);
    tr.themes.get_mut(QUOTE_GRADIENT).unwrap().animation.page.preset = AnimPreset::Cut;
    tr.edit_animation(|a| a.out_frames = 4);
    assert_eq!(tr.themes[QUOTE_GRADIENT].animation.page.out_frames, 9, "a theme with its own animation keeps it");
    // The quote look and its rule.
    tr.edit_quote(|q| {
        q.auto = false;
        q.gradient = [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0]];
        q.lines = 4;
    });
    assert!(!tr.quotes_auto() && tr.auto_rules.is_empty());
    let q = &tr.themes[QUOTE_GRADIENT];
    assert_eq!(q.layout.lines, Some(4));
    assert!(matches!(&q.fill, Fill::Gradient { stops, .. } if stops[0].1 == [0.0, 1.0, 0.0, 1.0] && stops[1].1 == [1.0, 0.0, 1.0, 1.0]));
    tr.set_quotes_auto(true);
    assert_eq!(tr.auto_rules, vec![AutoRule { kind: RuleKind::QuotedSpeech, theme: Some(QUOTE_GRADIENT.into()) }]);
}

/// A mark without `scope` (files in earlier versions, the migrated quote marks) is a word mark, and a
/// word mark is written without it.
#[test]
fn a_mark_without_a_scope_is_a_word_mark() {
    let m: ThemeMark = serde_json::from_value(json!({"source": "mix", "from": 0, "to": 5, "theme": "track"})).unwrap();
    assert_eq!(m.scope, Scope::Words);
    assert!(serde_json::to_value(&m).unwrap().get("scope").is_none());
    let c = ThemeMark { scope: Scope::Caption, ..m };
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["scope"], "caption");
    assert_eq!(serde_json::from_value::<ThemeMark>(v).unwrap(), c);
}

/// the layout hash covers what pages words, not how they are painted.
#[test]
fn the_layout_hash_ignores_paint() {
    let a = busy_theme();
    let h = a.layout_hash();
    let same = |f: &dyn Fn(&mut CaptionTheme)| {
        let mut b = a.clone();
        f(&mut b);
        b.layout_hash() == h
    };
    assert!(same(&|t| t.fill = Fill::Solid([1.0, 0.0, 0.0, 1.0])));
    assert!(same(&|t| t.stroke.colour = [0.0, 1.0, 0.0, 1.0]));
    assert!(same(&|t| t.shadow.on = !t.shadow.on));
    assert!(same(&|t| t.glow.on = !t.glow.on));
    assert!(same(&|t| t.active.kind = ActiveKind::Karaoke));
    assert!(same(&|t| t.future.opacity = 0.3));
    assert!(same(&|t| t.past.opacity = 0.3));
    assert!(same(&|t| t.emphasis.scale = 140.0));
    assert!(same(&|t| t.animation.page.out_frames = 11));
    assert!(same(&|t| t.name = "Other".into()));
    assert!(!same(&|t| t.text.size = 0.07));
    assert!(!same(&|t| t.text.font = "Arial".into()));
    assert!(!same(&|t| t.text.case = Case::Upper));
    assert!(!same(&|t| t.text.variations.clear()));
    assert!(!same(&|t| t.stroke.width = 0.01));
    assert!(!same(&|t| t.animation.reveal = None));
    assert!(!same(&|t| t.layout.lines = Some(1)));
    // A box round the lines widens them; its paint and a word pill don't page.
    assert!(same(&|t| t.background.colour = [1.0, 0.0, 0.0, 1.0]));
    assert!(same(&|t| t.background.opacity = 10.0));
    assert!(same(&|t| t.background.radius = 0.5));
    assert!(same(&|t| t.background.offset = [0.0, 0.0]));
    assert!(same(&|t| t.active.kind = ActiveKind::Box));
    assert!(!same(&|t| t.background.padding = 0.6));
    assert!(!same(&|t| t.background.kind = BoxKind::None));
    let mut word = a.clone();
    word.background.kind = BoxKind::Word;
    let hw = word.layout_hash();
    word.background.padding = 0.9;
    assert_eq!(word.layout_hash(), hw, "a word pill doesn't change what fits");
    // A theme without a box keeps the hash it had before boxes existed.
    let mut plain = a.clone();
    plain.background = Background::default();
    let mut padded = plain.clone();
    padded.background.padding = 1.5;
    assert_eq!(plain.layout_hash(), padded.layout_hash());
}

/// `set_rule` adds, changes and removes the one rule of a kind; `set_quotes_auto` is the same.
#[test]
fn set_rule_adds_changes_and_removes() {
    let mut tr = CaptionTrack::new(1, Mode::Short, 1080, 1920);
    assert_eq!(tr.rule(RuleKind::QuotedSpeech), None);
    tr.set_rule(RuleKind::QuotedSpeech, Some(TRACK.into()));
    tr.set_rule(RuleKind::QuotedSpeech, Some(QUOTE_GRADIENT.into()));
    assert_eq!(tr.auto_rules, vec![AutoRule { kind: RuleKind::QuotedSpeech, theme: Some(QUOTE_GRADIENT.into()) }]);
    assert!(tr.quotes_auto());
    tr.set_quotes_auto(false);
    assert!(tr.auto_rules.is_empty());
    tr.set_quotes_auto(true);
    assert_eq!(tr.rule(RuleKind::QuotedSpeech), Some(QUOTE_GRADIENT));
    tr.set_rule(RuleKind::QuotedSpeech, None);
    assert!(!tr.quotes_auto());
}

// ---------------------------------------------------------------- page animation

/// Themes saved before In / Out and tracks saved before themes render as
/// they did: Fade → Fade / Fade, Pop → Pop / Fade, Slide Up → Slide Up (eased in) / Fade,
/// Cut → Cut / Cut, the same frames; no past look, no idle.
#[test]
fn animation_migration_keeps_today() {
    let cases = [
        ("fade", PageKind::Fade, Ease::Linear, PageKind::Fade),
        ("pop", PageKind::Pop, Ease::Linear, PageKind::Fade),
        ("slideUp", PageKind::SlideUp, Ease::In, PageKind::Fade),
        ("cut", PageKind::Cut, Ease::Linear, PageKind::Cut),
    ];
    for (preset, i, ie, o) in cases {
        let page = json!({"preset": preset, "inFrames": 4, "outFrames": 7, "wordPop": true, "popAmount": 5, "wordPopAmount": 6});
        // A theme written earlier.
        let a: ThemeAnimation = serde_json::from_value(json!({"page": page})).unwrap();
        assert_eq!(a.page_in, PageAnim { kind: i, frames: 4, ease: ie }, "{preset}");
        assert_eq!(a.page_out, PageAnim { kind: o, frames: 7, ease: Ease::Linear }, "{preset}");
        assert_eq!((a.past, a.idle), (PastWords::default(), Idle::default()), "{preset}");
        assert!(a.page.word_pop && a.page.pop_amount == 5, "{preset}: the word pop and Pop amount stay");
        // Written again: the new fields, read back the same.
        let v = serde_json::to_value(&a).unwrap();
        assert!(v.get("pageIn").is_some() && v.get("past").is_none() && v.get("idle").is_none(), "{v}");
        assert_eq!(serde_json::from_value::<ThemeAnimation>(v).unwrap(), a);
        // A track saved before themes.
        let mut old = old_track();
        old["animation"] = page.clone();
        let tr: CaptionTrack = serde_json::from_value(old).unwrap();
        assert_eq!((tr.track_theme().animation.page_in.kind, tr.track_theme().animation.page_out.kind), (i, o), "{preset}");
        // Every mode's default.
        for m in [Mode::Long, Mode::Short, Mode::SingleWord] {
            let a = ThemeAnimation::from_page(Animation::for_mode(m));
            assert_eq!((a.page_in.frames, a.page_out.frames), (Animation::for_mode(m).in_frames, Animation::for_mode(m).out_frames));
        }
    }
}

/// Files name the kinds: new ones go at the end and none is renamed.
#[test]
fn page_kind_is_append_only() {
    fn names<T: serde::Serialize>(v: &[T]) -> Vec<String> {
        v.iter().map(|x| serde_json::to_value(x).unwrap().as_str().unwrap_or_default().to_string()).collect()
    }
    // Each match must name every variant: a variant added later fails here.
    let page = |k: PageKind| match k {
        PageKind::Cut
        | PageKind::Fade
        | PageKind::Pop
        | PageKind::ScaleIn
        | PageKind::SlideUp
        | PageKind::SlideDown
        | PageKind::SlideLeft
        | PageKind::SlideRight
        | PageKind::BlurIn
        | PageKind::DropIn
        | PageKind::Bounce
        | PageKind::Wipe
        | PageKind::TrackingIn
        | PageKind::Typewriter
        | PageKind::Build
        | PageKind::WordsOut => (),
    };
    let ease = |e: Ease| match e {
        Ease::Linear | Ease::Out | Ease::InOut | Ease::Back | Ease::In => (),
    };
    let past = |k: PastKind| match k {
        PastKind::Keep | PastKind::Dim | PastKind::Shrink | PastKind::Fade | PastKind::Colour => (),
    };
    let idle = |k: IdleKind| match k {
        IdleKind::Off | IdleKind::Float | IdleKind::Wiggle | IdleKind::Pulse => (),
    };
    PageKind::ALL.iter().for_each(|k| page(*k));
    Ease::ALL.iter().for_each(|e| ease(*e));
    PastKind::ALL.iter().for_each(|k| past(*k));
    IdleKind::ALL.iter().for_each(|k| idle(*k));
    assert_eq!(
        names(&PageKind::ALL),
        [
            "cut",
            "fade",
            "pop",
            "scaleIn",
            "slideUp",
            "slideDown",
            "slideLeft",
            "slideRight",
            "blurIn",
            "dropIn",
            "bounce",
            "wipe",
            "trackingIn",
            "typewriter",
            "build",
            "wordsOut"
        ]
    );
    assert_eq!(names(&Ease::ALL), ["linear", "out", "inOut", "back", "in"]);
    assert_eq!(names(&PastKind::ALL), ["keep", "dim", "shrink", "fade", "colour"]);
    assert_eq!(names(&IdleKind::ALL), ["off", "float", "wiggle", "pulse"]);
    // The command ids are the file names.
    for k in PageKind::ALL {
        assert_eq!(PageKind::from_id(k.id()), Some(k));
        assert_eq!(serde_json::to_value(k).unwrap(), json!(k.id()));
    }
    for e in Ease::ALL {
        assert_eq!(serde_json::to_value(e).unwrap(), json!(e.id()));
    }
}

/// The old one-preset edits keep In / Out in step: a new preset sets the pair, frames only their
/// side; a newer In kind survives a frames edit; a theme sharing the track's animation follows.
#[test]
fn legacy_animation_edits_drive_in_and_out() {
    let mut tr = CaptionTrack::new(1, Mode::Long, 1920, 1080);
    tr.edit_theme_animation(|a| a.set_in_out(Some(PageAnim { kind: PageKind::SlideLeft, frames: 8, ease: Ease::Back }), None));
    let a = &tr.track_theme().animation;
    assert_eq!((a.page_in.kind, a.page.in_frames, a.page.preset), (PageKind::SlideLeft, 8, AnimPreset::Fade));
    tr.edit_animation(|a| a.in_frames = 5);
    let a = tr.track_theme().animation.clone();
    assert_eq!(a.page_in, PageAnim { kind: PageKind::SlideLeft, frames: 5, ease: Ease::Back });
    tr.edit_animation(|a| a.preset = AnimPreset::Pop);
    let a = tr.track_theme().animation.clone();
    assert_eq!((a.page_in.kind, a.page_out.kind), (PageKind::Pop, PageKind::Fade));
    // The quote theme shared the track's animation and still does.
    let q = tr.ensure_quote_theme();
    assert!(tr.themes[&q].animation.same_motion(&tr.track_theme().animation));
    tr.edit_theme_animation(|a| a.idle.kind = IdleKind::Float);
    assert_eq!(tr.themes[&q].animation.idle.kind, IdleKind::Float);
    assert!(tr.themes[&q].animation.reveal.is_some(), "the quote theme keeps its reveal");
}

/// The quote reveal is the quote theme's Word In (a rise, words not drawn until spoken) and the
/// old single-word pop is a Pop: nothing is rewritten in the file, both are read through
/// `effective_word_in` / `word_pop`, and a theme of its own wins over both.
#[test]
fn reveal_migrates_to_word_in() {
    let q = QuoteStyle { rise: 0.45, reveal_frames: 7, ..QuoteStyle::default() };
    let mut th = CaptionTheme::from_quote(&q, &Style::default(), Animation::default());
    assert_eq!(th.animation.effective_word_in(), WordIn { kind: WordKind::Rise, frames: 7, ease: Ease::Out, amount: 0.45, future: FutureWords::Hidden });
    // An older file: written the same again (no `wordIn`, no `character`).
    let v = serde_json::to_value(&th.animation).unwrap();
    assert!(v.get("wordIn").is_none() && v.get("character").is_none(), "{v}");
    // The track look has none.
    assert_eq!(CaptionTheme::default().animation.effective_word_in().kind, WordKind::None);
    // The single-word pop.
    let single = ThemeAnimation::from_page(Animation::for_mode(Mode::SingleWord));
    assert_eq!(single.word_pop(), Some((3, 3)));
    assert_eq!(ThemeAnimation::from_page(Animation::for_mode(Mode::Long)).word_pop(), None);
    let mut own = single.clone();
    own.word_in = Some(WordIn { kind: WordKind::Pop, frames: 5, amount: 12.0, ..WordIn::default() });
    assert_eq!(own.word_pop(), Some((5, 12)));
    own.word_in = Some(WordIn { kind: WordKind::Fade, ..WordIn::default() });
    assert_eq!(own.word_pop(), None, "a Word In of its own replaces the old pop");
    // A rise of the theme's own follows the quote view's rise.
    th.animation.word_in = Some(th.animation.effective_word_in());
    let old = th.to_quote(true);
    let new = QuoteStyle { rise: 0.8, reveal_frames: 3, ..old.clone() };
    assert!(th.apply_quote(&old, &new));
    assert_eq!((th.animation.word_in.map(|w| w.amount), th.animation.word_in.map(|w| w.frames)), (Some(0.8), Some(3)));
    // Read back from a file.
    let back: ThemeAnimation = serde_json::from_value(serde_json::to_value(&th.animation).unwrap()).unwrap();
    assert_eq!(back, th.animation);
}

/// Files name the earlier kinds: new ones go at the end and none is renamed.
#[test]
fn word_and_character_kinds_are_append_only() {
    fn names<T: serde::Serialize>(v: &[T]) -> Vec<String> {
        v.iter().map(|x| serde_json::to_value(x).unwrap().as_str().unwrap_or_default().to_string()).collect()
    }
    // Each match must name every variant: a variant added later fails here.
    let word = |k: WordKind| match k {
        WordKind::None
        | WordKind::Fade
        | WordKind::Pop
        | WordKind::Rise
        | WordKind::Drop
        | WordKind::Slide
        | WordKind::Blur
        | WordKind::ScaleBounce
        | WordKind::ColourFlip
        | WordKind::Typewriter => (),
    };
    let ch = |k: CharKind| match k {
        CharKind::None | CharKind::Typewriter | CharKind::ScrambleIn | CharKind::Drop => (),
    };
    let motion = |m: Motion| match m {
        Motion::Bounce | Motion::Shake => (),
    };
    let future = |f: FutureWords| match f {
        FutureWords::Hidden | FutureWords::Dimmed => (),
    };
    WordKind::ALL.iter().for_each(|k| word(*k));
    CharKind::ALL.iter().for_each(|k| ch(*k));
    Motion::ALL.iter().for_each(|m| motion(*m));
    [FutureWords::Hidden, FutureWords::Dimmed].iter().for_each(|f| future(*f));
    assert_eq!(names(&WordKind::ALL), ["none", "fade", "pop", "rise", "drop", "slide", "blur", "scaleBounce", "colourFlip", "typewriter"]);
    assert_eq!(names(&CharKind::ALL), ["none", "typewriter", "scrambleIn", "drop"]);
    assert_eq!(names(&Motion::ALL), ["bounce", "shake"]);
    assert_eq!(names(&[FutureWords::Hidden, FutureWords::Dimmed]), ["hidden", "dimmed"]);
    for k in WordKind::ALL {
        assert_eq!(WordKind::from_id(k.id()), Some(k));
        assert_eq!(serde_json::to_value(k).unwrap(), json!(k.id()));
    }
    for k in CharKind::ALL {
        assert_eq!(CharKind::from_id(k.id()), Some(k));
    }
    for m in Motion::ALL {
        assert_eq!(Motion::from_id(m.id()), Some(m));
    }
    assert_eq!(WordKind::from_id("colorFlip"), Some(WordKind::ColourFlip));
    // A motion alone is a kind; a look plus a motion is a look with `motion`.
    let a = ActiveWord { kind: ActiveKind::Shake, ..ActiveWord::default() };
    assert_eq!((a.look(), a.motion()), (ActiveKind::None, Some(Motion::Shake)));
    let a = ActiveWord { kind: ActiveKind::Glow, motion: Some(Motion::Bounce), ..ActiveWord::default() };
    assert_eq!((a.look(), a.motion()), (ActiveKind::Glow, Some(Motion::Bounce)));
    // The old view names it now (it read as None).
    assert_eq!(ActiveKind::Glow.highlight(), Highlight::Glow);
    for k in ActiveKind::ALL {
        assert_eq!(ActiveKind::from_highlight(k.highlight()), k, "{k:?} round-trips through the old view");
    }
}

/// The Word In and the character animation are the theme's own: the track's animation edits
/// don't copy them into the quote theme (its Word In is its reveal), and they survive those edits.
#[test]
fn word_in_is_not_shared_with_other_themes() {
    let mut tr = CaptionTrack::new(1, Mode::Long, 1920, 1080);
    let q = tr.ensure_quote_theme();
    assert!(tr.edit_track_theme(|t| {
        t.animation.word_in = Some(WordIn { kind: WordKind::Pop, amount: 8.0, ..WordIn::default() });
        t.animation.character = CharAnim { kind: CharKind::Drop, frames: 3 };
    }));
    assert!(tr.themes[&q].animation.word_in.is_none());
    assert_eq!(tr.themes[&q].animation.effective_word_in().kind, WordKind::Rise);
    tr.edit_theme_animation(|a| a.idle.kind = IdleKind::Pulse);
    assert_eq!(tr.themes[&q].animation.idle.kind, IdleKind::Pulse, "the quote theme still shares the motion");
    assert!(tr.themes[&q].animation.word_in.is_none() && tr.themes[&q].animation.character.is_none());
    let own = &tr.track_theme().animation;
    assert_eq!((own.word_in.map(|w| w.kind), own.character.kind), (Some(WordKind::Pop), CharKind::Drop));
    assert!(!tr.edit_track_theme(|_| {}), "no change, no edit");
}

/// The background box: its kinds and the active word's Box / Underline are
/// append-only; a theme without a box (every file before it) reads `background: None` and writes
/// no `background`; Box / Underline have no animator look and no old-view name.
#[test]
fn background_box_kinds_and_old_themes() {
    fn names<T: serde::Serialize>(v: &[T]) -> Vec<String> {
        v.iter().map(|x| serde_json::to_value(x).unwrap().as_str().unwrap_or_default().to_string()).collect()
    }
    let all = |k: BoxKind| match k {
        BoxKind::None | BoxKind::Lines | BoxKind::Block | BoxKind::Word => (),
    };
    BoxKind::ALL.iter().for_each(|k| all(*k));
    assert_eq!(names(&BoxKind::ALL), ["none", "lines", "block", "word"]);
    assert!(BoxKind::ALL.iter().all(|k| BoxKind::from_id(k.id()) == Some(*k) && names(&[*k]) == [k.id()]));
    // An old theme (no `background`, no emphasis box).
    let old: CaptionTheme = serde_json::from_value(json!({"name": "Old", "emphasis": {"scale": 120.0}})).unwrap();
    assert_eq!(old.background, Background::default());
    assert_eq!(old.background.kind, BoxKind::None);
    assert!(old.emphasis.background.is_none());
    let v = serde_json::to_value(&old).unwrap();
    assert!(v.get("background").is_none(), "{v}");
    assert!(v["emphasis"].get("background").is_none(), "{v}");
    // A partial background fills the rest from the defaults.
    let t: CaptionTheme = serde_json::from_value(json!({"background": {"kind": "lines"}})).unwrap();
    assert_eq!(t.background, Background { kind: BoxKind::Lines, ..Background::default() });
    assert_eq!(serde_json::to_value(&t).unwrap()["background"]["kind"], "lines");
    for k in [ActiveKind::Box, ActiveKind::Underline] {
        let a = ActiveWord { kind: k, ..ActiveWord::default() };
        assert_eq!((a.look(), a.motion()), (ActiveKind::None, None), "{k:?} is drawn by the caption box");
        assert_ne!(k.highlight(), Highlight::None, "named in the old view");
    }
    assert_eq!(Background { kind: BoxKind::Word, ..Background::default() }.line_padding(), 0.0);
    assert_eq!(Background { kind: BoxKind::Block, padding: 0.4, ..Background::default() }.line_padding(), 0.4);
}

/// Files name the transition kinds: new ones go at the end and none is renamed;
/// migrated and default themes keep Cut and save without the field.
#[test]
fn transition_kind_is_append_only() {
    let kind = |k: TransitionKind| match k {
        TransitionKind::Cut
        | TransitionKind::Crossfade
        | TransitionKind::PushUp
        | TransitionKind::Slide
        | TransitionKind::ScaleThrough
        | TransitionKind::BlurThrough
        | TransitionKind::Flow => (),
    };
    TransitionKind::ALL.iter().for_each(|k| kind(*k));
    let names: Vec<String> = TransitionKind::ALL.iter().map(|x| serde_json::to_value(x).unwrap().as_str().unwrap_or_default().to_string()).collect();
    assert_eq!(names, ["cut", "crossfade", "pushUp", "slide", "scaleThrough", "blurThrough", "flow"]);
    for k in TransitionKind::ALL {
        assert_eq!(TransitionKind::from_id(k.id()), Some(k));
        assert_eq!(serde_json::to_value(k).unwrap(), json!(k.id()));
    }
    // Default and migrated themes cut, and save without the field (byte-equal with the files).
    for th in [CaptionTheme::default(), CaptionTheme::from_quote(&QuoteStyle::default(), &Style::default(), Animation::default())] {
        assert_eq!(th.animation.transition.kind, TransitionKind::Cut);
        assert!(!th.animation.transition.is_on());
        assert!(serde_json::to_value(&th.animation).unwrap().get("transition").is_none());
    }
    let tr = CaptionTrack::new(1, Mode::Short, 1920, 1080);
    assert_eq!(tr.track_theme().animation.transition, Transition::default());
    // A transition survives a round trip and is part of the shared motion.
    let a = ThemeAnimation { transition: Transition { kind: TransitionKind::PushUp, frames: 6, ease: Ease::Linear }, ..ThemeAnimation::default() };
    let back: ThemeAnimation = serde_json::from_value(serde_json::to_value(&a).unwrap()).unwrap();
    assert_eq!(back, a);
    let mut b = ThemeAnimation::default();
    assert!(!b.same_motion(&a));
    b.take_motion(&a);
    assert!(b.same_motion(&a));
    assert_eq!(b.transition, a.transition);
}

/// A transition's length moves pages (the pages overlap by it), its kind and ease
/// don't; a theme that cuts keeps its hash whatever frames it holds.
#[test]
fn the_layout_hash_includes_the_transition_length_only_when_on() {
    let mut a = CaptionTheme::default();
    let cut = a.layout_hash();
    a.animation.transition.frames = 12;
    assert_eq!(a.layout_hash(), cut, "a cut has no overlap");
    a.animation.transition.kind = TransitionKind::Crossfade;
    let on = a.layout_hash();
    assert_ne!(on, cut);
    a.animation.transition.kind = TransitionKind::Flow;
    a.animation.transition.ease = Ease::Back;
    assert_eq!(a.layout_hash(), on, "kind and ease don't page");
    a.animation.transition.frames = 5;
    assert_ne!(a.layout_hash(), on);
}

/// One past-words look: a theme's old `past` look (in earlier versions) loads as
/// the animation's Past words (an opacity → Dim at that amount, a colour → Colour) and is no
/// longer written; a file with both keeps the animation's.
#[test]
fn the_old_past_look_loads_as_the_animation_past_words() {
    let track = |theme: serde_json::Value| -> CaptionTrack { serde_json::from_value(json!({"id": 1, "themes": {"track": theme}, "theme": "track"})).unwrap() };
    let t = track(json!({"past": {"opacity": 0.5}}));
    let th = t.track_theme();
    assert_eq!((th.animation.past.kind, th.animation.past.amount), (PastKind::Dim, 50.0));
    assert_eq!(th.past, WordLook::default());
    let saved = serde_json::to_value(th).unwrap();
    assert!(saved.get("past").is_none(), "the old field isn't written: {saved}");
    assert_eq!(saved["animation"]["past"]["kind"], "dim");
    let t = track(json!({"past": {"opacity": 1.0, "colour": [0.5, 0.5, 0.5, 1.0]}}));
    assert_eq!((t.track_theme().animation.past.kind, t.track_theme().animation.past.colour), (PastKind::Colour, Some([0.5, 0.5, 0.5, 1.0])));
    // Both: the animation's stays.
    let t = track(json!({"past": {"opacity": 0.3}, "animation": {"past": {"kind": "shrink", "amount": 80.0}}}));
    assert_eq!((t.track_theme().animation.past.kind, t.track_theme().animation.past.amount), (PastKind::Shrink, 80.0));
    // A round trip changes nothing more.
    let again: CaptionTrack = serde_json::from_value(serde_json::to_value(&t).unwrap()).unwrap();
    assert_eq!(again.track_theme(), t.track_theme());
}

// ---- speakers

/// A track's speakers and options save and load; an old file loads with none, and a track with
/// the defaults writes nothing new (so old files stay byte-equal).
#[test]
fn speakers_and_their_options_survive_a_save_and_an_old_file_has_none() {
    use crate::captions::{Speaker, SpeakerLabel, SpeakerOpts};
    let mut tr = CaptionTrack::new(5, Mode::Long, 1920, 1080);
    let plain = serde_json::to_value(&tr).unwrap();
    assert!(plain.get("speakers").is_none() && plain.get("speakerOpts").is_none(), "defaults aren't written");
    tr.speakers = vec![Speaker { id: 1, name: "Ana".into() }, Speaker { id: 2, name: Speaker::default_name(2) }];
    tr.speaker_opts = SpeakerOpts { label: SpeakerLabel::Prefix, break_on_change: false, dashes: true };
    tr.auto_rules.push(AutoRule { kind: RuleKind::Speaker(2), theme: Some(TRACK.into()) });
    let (p, cid) = project_with(tr.clone());
    let a = p.to_file_json().unwrap();
    let q = Project::from_json(&a).unwrap();
    let back = &q.comp(cid).unwrap().captions.as_ref().unwrap().tracks[0];
    assert_eq!(*back, tr);
    assert_eq!(back.speaker_name(1), "Ana");
    assert_eq!(back.speaker_name(2), "Speaker 2");
    assert_eq!(back.speaker_name(9), "Speaker 9", "an id the track doesn't list");
    assert_eq!(back.rule(RuleKind::Speaker(2)), Some(TRACK));
    assert_eq!(back.rule(RuleKind::Speaker(1)), None);
    assert_eq!(q.to_file_json().unwrap(), a);
    // Written in the camelCase the other options use.
    let v = serde_json::to_value(&tr).unwrap();
    assert_eq!(v["speakerOpts"], json!({"label": "prefix", "breakOnChange": false, "dashes": true}));
    assert_eq!(v["autoRules"][0]["kind"], json!({"speaker": 2}));
    // A track from before speakers: none, the default options (a page breaks at a change, once
    // any word has a speaker), labels off.
    let old: CaptionTrack = serde_json::from_value(json!({"id": 1, "name": "C", "mode": "short"})).unwrap();
    assert!(old.speakers.is_empty());
    assert_eq!(old.speaker_opts, SpeakerOpts { label: SpeakerLabel::Off, break_on_change: true, dashes: false });
    // A partial options object fills the rest with the defaults.
    let part: CaptionTrack = serde_json::from_value(json!({"id": 1, "speakerOpts": {"dashes": true}})).unwrap();
    assert_eq!(part.speaker_opts, SpeakerOpts { dashes: true, ..SpeakerOpts::default() });
}

/// One rule per speaker; a quoted-speech rule and the speaker rules coexist.
#[test]
fn a_speaker_rule_is_one_rule_per_speaker() {
    let mut tr = CaptionTrack::new(1, Mode::Long, 1920, 1080);
    tr.themes.insert("loud".into(), busy_theme());
    tr.set_rule(RuleKind::Speaker(1), Some("loud".into()));
    tr.set_rule(RuleKind::Speaker(2), Some(TRACK.into()));
    tr.set_rule(RuleKind::Speaker(1), Some(TRACK.into()));
    assert_eq!(tr.auto_rules.len(), 2);
    assert_eq!(tr.rule(RuleKind::Speaker(1)), Some(TRACK));
    tr.set_rule(RuleKind::QuotedSpeech, Some("loud".into()));
    tr.set_rule(RuleKind::Speaker(2), None);
    assert_eq!(tr.auto_rules.iter().map(|r| r.kind).collect::<Vec<_>>(), vec![RuleKind::Speaker(1), RuleKind::QuotedSpeech]);
}
