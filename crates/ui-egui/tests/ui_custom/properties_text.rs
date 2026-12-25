//! The Properties panel's Text section: the
//! animation presets next to the font rows, Stroke turned on at 0 px, and the "Mixed" font style.

use effectcraft_engine::Session;
use effectcraft_engine::keyframe::{CharStyle, StyleRun, TextDoc, Value as KV};
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

/// A 1920×1080 comp with one text layer (selected) and the Properties panel; returns its id.
fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Lyrics", "width": 1920, "height": 1080, "duration": 10, "fps": 30})).unwrap();
    let layer = s.execute("layer.newText", json!({"text": "Neon lights tonight"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Properties);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(5);
    (h, layer)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> [f32; 4] {
    h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect
}

/// The centre of element `id`, scrolled into view in the Properties page first (the page
/// of the Inspector, shorter than the old Properties frame).
fn center(h: &mut Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    for _ in 0..60 {
        let (r, body) = (rect(h, id), rect(h, "panel.Properties"));
        let (top, bottom) = (body[1] + 4.0, body[1] + body[3] - 4.0);
        if r[1] >= top && r[1] + r[3] <= bottom {
            break;
        }
        h.event(Event::PointerMoved(pos2(body[0] + body[2] / 2.0, body[1] + body[3] / 2.0)));
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, if r[1] < top { 40.0 } else { -40.0 }),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(2);
    }
    let r = rect(h, id);
    pos2(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    // Away, and past the double-click time, so a next click is a click of its own.
    h.input_mut().events.push(Event::PointerMoved(pos2(5.0, 5.0)));
    h.run_steps(30);
}

fn doc(h: &Harness<'_, EffectcraftApp>, layer: u64) -> TextDoc {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
    match &l.props.prop("text/sourceText").unwrap().value {
        KV::Text(d) => d.as_ref().clone(),
        v => panic!("not text: {v:?}"),
    }
}

/// The Text section's header has the Text Animation Presets (above the font rows,
/// where a short panel still shows them), and a pick applies the preset.
#[test]
fn the_text_section_offers_the_animation_presets_by_the_font_rows() {
    let _turn = crate::common::turn();
    let (mut h, layer) = harness();
    let top = rect(&h, "properties.text.presets");
    assert!(top[1] < rect(&h, "properties.text.font")[1], "above the font rows: {top:?}");
    let at = center(&mut h, "properties.text.presets");
    click(&mut h, at);
    let (_, name) = effectcraft_engine::text_presets().into_iter().next().expect("a preset");
    h.get_by_label(&name).click();
    h.run_steps(3);
    let ran: Vec<_> = h.state().session.journal.iter().filter(|(id, _)| id == "layer.applyTextPreset").map(|(_, p)| p.clone()).collect();
    assert_eq!(ran.len(), 1, "{ran:?} {}", h.state().ui.status);
    assert_eq!(ran[0]["layer"].as_u64(), Some(layer));
}

/// Ticking Stroke on a text with a 0 px stroke also sets 4 px (nothing showed until
/// W was typed); a stroke that has a width keeps it.
#[test]
fn stroke_turned_on_at_zero_width_gets_four_pixels() {
    let _turn = crate::common::turn();
    let (mut h, layer) = harness();
    assert!(!doc(&h, layer).apply_stroke && doc(&h, layer).stroke_width == 0.0, "a plain text has no stroke");
    let at = center(&mut h, "properties.text.stroke.enabled");
    click(&mut h, at);
    let d = doc(&h, layer);
    assert!(d.apply_stroke && d.stroke_width == 4.0, "on, 4 px: {} {}", d.apply_stroke, d.stroke_width);
    // Off and on again with 9 px: the width stays.
    // (A width turns the stroke on, so the width first, then off.)
    h.state_mut().session.execute("layer.setText", json!({"layer": layer, "strokeWidth": 9.0})).unwrap();
    h.state_mut().session.execute("layer.setText", json!({"layer": layer, "applyStroke": false})).unwrap();
    h.run_steps(3);
    let d = doc(&h, layer);
    assert!(!d.apply_stroke && d.stroke_width == 9.0, "set: {} {}", d.apply_stroke, d.stroke_width);
    let at = center(&mut h, "properties.text.stroke.enabled");
    click(&mut h, at);
    let d = doc(&h, layer);
    assert!(d.apply_stroke && d.stroke_width == 9.0, "{} {}", d.apply_stroke, d.stroke_width);
}

/// The Font style drop-down says "Mixed" when the text's runs use different styles
/// (it showed the base style, Bold, over Regular letters); one style shows that style.
#[test]
fn the_font_style_reads_mixed_for_mixed_runs() {
    use effectcraft_ui_egui::panels::properties_extra::style_label;
    let run = |style: &str, len: usize| StyleRun { len, style: CharStyle { style: style.into(), ..CharStyle::default() } };
    let mut d = TextDoc { text: "Neon lights".into(), style: "Bold".into(), ..TextDoc::default() };
    assert_eq!(style_label(&d), "Bold", "no runs: the base style");
    d.runs = vec![run("Regular", 5), run("Bold", 6)];
    assert_eq!(style_label(&d), "Mixed");
    d.runs = vec![run("Regular", 5), run("Regular", 6)];
    assert_eq!(style_label(&d), "Regular", "one style in every run");
    // The style alone (Bold in two fonts), and the runs the text has (a
    // run left past the end of a shortened text is not shown).
    let font = |font: &str, len: usize| StyleRun { len, style: CharStyle { font: font.into(), style: "Bold".into(), ..CharStyle::default() } };
    d.runs = vec![font("Inter", 5), font("Arial", 6)];
    assert_eq!(style_label(&d), "Bold", "one style in two fonts");
    d.text = "Neon".into();
    d.runs = vec![run("Regular", 4), run("Bold", 7)];
    assert_eq!(style_label(&d), "Regular", "the runs past the text's end don't count");
}
