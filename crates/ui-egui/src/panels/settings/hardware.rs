//! Settings ▸ Memory & CPU ▸ Hardware Allowance (`effectcraft_engine::hardware`):
//! the load preset, the hardware Hollistic detected, and the four limits with what each covers.
//! Under Automatic, Small, Medium and Large the limits show the values the preset resolves to on
//! this machine and can't be edited; Custom edits them (it starts from the previous preset's).
//!
//! Automation ids: `settings.hardware.preset`, `settings.hardware.detected`,
//! `settings.hardware.ramGb`, `settings.hardware.vramGb`, `settings.hardware.gpuPercent`,
//! `settings.hardware.cpuPercent`, and each limit's line `settings.hardware.<key>.note`.

use effectcraft_engine::hardware::{Allowance, HardwareFacts, PRESETS, Preset, cache_cap, gb1};
use egui::{RichText, vec2};
use serde_json::json;

use super::{Act, reg};
use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;

/// The label column, as the page's other rows.
const LABEL_W: f32 = 250.0;

/// `16` or `11.9`: whole numbers without a decimal.
fn num(x: f64) -> String {
    if (x - x.round()).abs() < 0.05 { format!("{}", x.round() as i64) } else { format!("{x:.1}") }
}

/// The VRAM limit's note: what the allowance `a` does on a card of `card` GB (`None`: not measured
/// yet) with the editor's GPU budgets summing to `editor` bytes.
fn vram_note(a: &Allowance, card: Option<&str>, editor: u64) -> String {
    // Large and a Custom VRAM of the whole card limit nothing: as Automatic.
    match (a.vram_limited, card, a.vram_permille) {
        // Automatic on a small card scales the editor's caches; Large keeps them
        // whole (translations tabled: no row).
        (false, Some(card), _) if a.is_automatic() && a.editor_vram_permille(editor) < 1000 => format!(
            "of {card} GB: the AI models size themselves from the card; on a card under 12 GB the editor's GPU caches shrink to {} GB (Large keeps their {} GB).",
            num(gb1(a.editor_vram(editor))),
            num(gb1(editor))
        ),
        (false, Some(card), _) => {
            tr_args("of {} GB: the AI models size themselves from the card (AI Add-ons ▸ Details for experts ▸ Memory shows how).", &[&card])
        }
        (true, Some(card), _) => {
            let ai = a.ai_vram(editor).map_or_else(String::new, |v| num(gb1(v)));
            tr_args("of {} GB: AI models up to {} GB, the editor's GPU caches {} GB.", &[&card, &ai, &num(gb1(a.editor_vram(editor)))])
        }
        (_, None, Some(p)) => tr_args("{} % of the graphics card: its size is known once the AI engine has run.", &[&(p / 10)]),
        (_, None, None) => tr("The graphics card's memory is known once the AI engine has run.").to_string(),
    }
}

/// The detected-hardware line, translated piece by piece.
fn detected(f: &HardwareFacts) -> String {
    let ram = match f.ram_total {
        Some(t) => tr_args("{} GB RAM", &[&num(gb1(t).round())]),
        None => tr("RAM not measured yet").to_string(),
    };
    let gpu = match (&f.gpu_name, f.vram_total) {
        (Some(n), Some(v)) if f.cuda => format!("{n} {} GB (CUDA)", num(gb1(v).round())),
        (Some(n), Some(v)) => format!("{n} {} GB", num(gb1(v).round())),
        (Some(n), None) if f.integrated => tr_args("{} (integrated, shares system RAM)", &[n]),
        (Some(n), None) => n.clone(),
        (None, _) => tr("no graphics card found yet").to_string(),
    };
    let cores = tr_args("{} cores", &[&f.cores]);
    tr_args("Detected: {}", &[&format!("{ram} · {gpu} · {cores}")])
}

/// One limit: the label, its value (editable in Custom), the unit, and a dim line under it.
#[allow(clippy::too_many_arguments)]
fn row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    acts: &mut Vec<Act>,
    key: &str,
    label: &str,
    unit: &str,
    value: Option<f64>,
    range: (f64, f64),
    editable: bool,
    note: &str,
) {
    let id = format!("settings.{key}");
    ui.horizontal(|ui| {
        ui.add_sized(vec2(LABEL_W, 18.0), egui::Label::new(format!("{}:", tr(label))).truncate());
        let r = match value {
            Some(mut x) => {
                let gb = unit == "GB";
                let drag = egui::DragValue::new(&mut x).range(range.0..=range.1).speed(if gb { 0.1 } else { 0.5 }).update_while_editing(false);
                let drag = if gb { drag.fixed_decimals(1) } else { drag.fixed_decimals(0) };
                let r = ui.add_enabled(editable, crate::widgets::drag_value(drag));
                crate::a11y::name(&r, tr(label)); // Named (upstream's accessibility audit)
                ui.label(RichText::new(tr(unit)).color(t.text_dim));
                if r.changed() {
                    acts.push(Act::Set(key.into(), if gb { json!((x * 10.0).round() / 10.0) } else { json!(x.round() as i64) }));
                }
                r.on_disabled_hover_text(tr("Choose Custom to set this yourself"))
            }
            None => ui.label(RichText::new("—").color(t.text_dim)),
        };
        reg(app, &id, &r, label);
    });
    ui.horizontal(|ui| {
        ui.add_space(LABEL_W + ui.spacing().item_spacing.x);
        ui.vertical(|ui| {
            ui.set_max_width((ui.available_width()).max(200.0));
            let r = ui.add(egui::Label::new(RichText::new(note).size(11.5).color(t.text_dim)).wrap());
            reg(app, &format!("{id}.note"), &r, note);
        });
    });
    ui.add_space(2.0);
}

/// The section's rows (drawn in place of `hardware.preset`; the other `hardware.*` settings are
/// drawn here too).
pub(super) fn ui(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, acts: &mut Vec<Act>) {
    let h = app.session.prefs.hardware.clone();
    let facts = app.session.hardware.facts.clone();
    let a: Allowance = app.session.hardware.current();
    let preset = Preset::parse(&h.preset);
    let custom = preset == Preset::Custom;
    // The preset.
    ui.horizontal(|ui| {
        ui.add_sized(vec2(LABEL_W, 18.0), egui::Label::new(format!("{}:", tr("Load Preset"))).truncate());
        let r = craft_ui::ComboBox::from_id_salt(("settings", "hardware.preset"))
            .selected_text(tr(preset.label()))
            .width(220.0)
            .show_ui(ui, |ui| {
                for (l, v) in PRESETS {
                    if ui.selectable_label(*v == preset.id(), tr(l)).clicked() {
                        acts.push(Act::Set("hardware.preset".into(), json!(v)));
                    }
                }
            })
            .response;
        crate::a11y::name(&r, tr("Load Preset"));
        reg(app, "settings.hardware.preset", &r, "Load Preset");
    });
    let line = detected(&facts);
    ui.horizontal(|ui| {
        ui.add_space(LABEL_W + ui.spacing().item_spacing.x);
        ui.vertical(|ui| {
            let r = ui.add(egui::Label::new(RichText::new(&line).size(11.5).color(t.text_dim)).wrap());
            reg(app, "settings.hardware.detected", &r, &line);
        });
    });
    ui.add_space(4.0);
    let cores = facts.cores.max(1);
    let editor = effectcraft_engine::render::ai::editor_vram();
    // RAM.
    let total = facts.ram_total.map(|r| num(gb1(r)));
    let ram_note = match (preset, &total) {
        (_, None) => tr("Known after the first memory reading (a few seconds after start).").to_string(),
        (Preset::Automatic, Some(total)) => {
            tr_args("of {} GB: what RAM Reserved for Other Applications leaves. The RAM caches use their own budgets below.", &[total])
        }
        (_, Some(total)) => {
            let cap = cache_cap(&h, app.session.prefs.memory.ram_reserved_gb, facts.ram_total).map_or_else(String::new, |c| num(gb1(c)));
            tr_args("of {} GB: the RAM caches take at most {} GB of it; without an NVIDIA (CUDA) card the AI models plan with the rest.", &[total, &cap])
        }
    };
    let ram_max = facts.ram_total.map_or(1024.0, |r| gb1(r.saturating_sub(effectcraft_engine::hardware::CUSTOM_OS_KEEPS)).max(1.0));
    row(app, ui, t, acts, "hardware.ramGb", "RAM", "GB", a.ram.map(gb1), (1.0, ram_max), custom, &ram_note);
    // VRAM.
    let card = facts.vram_total.map(|v| num(gb1(v)));
    let vram_note = vram_note(&a, card.as_deref(), editor);
    let vram_max = facts.vram_total.map_or(256.0, gb1);
    let vram = a.vram.map(gb1).or_else(|| custom.then_some(h.vram_gb));
    row(app, ui, t, acts, "hardware.vramGb", "VRAM", "GB", vram, (0.5, vram_max.max(0.5)), custom, &vram_note);
    // GPU %.
    let gpu_note = if a.gpu_percent >= 100 {
        tr("No limit: AI work and background caching use the GPU whenever they have work.").to_string()
    } else {
        tr("Hollistic pauses between AI steps and background caching to keep its share of the GPU near this (a duty cycle, not a hardware limit).").to_string()
    };
    row(app, ui, t, acts, "hardware.gpuPercent", "GPU", "%", Some(f64::from(a.gpu_percent)), (10.0, 100.0), custom, &gpu_note);
    // CPU %.
    let render = a.render_threads(cores);
    let cpu_note = match a.worker_threads(cores) {
        None => tr_args("{} preview render threads; the AI worker uses every core.", &[&render]),
        Some(n) => tr_args("{} of {} preview render threads (now); the AI worker uses {} threads from its next start.", &[&render, &cores, &n]),
    };
    row(app, ui, t, acts, "hardware.cpuPercent", "CPU", "%", Some(f64::from(a.cpu_percent)), (10.0, 100.0), custom, &cpu_note);
}

/// The VRAM note says when Automatic shrinks the editor's GPU caches on a
/// small card, and that Large keeps them whole.
#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::hardware::resolve;
    use effectcraft_engine::prefs::Hardware;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_vram_note_says_automatic_shrinks_the_editors_caches_on_a_small_card() {
        let editor = (1536 + 256 + 1024) << 20;
        let note = |preset: &str, gib: u64| {
            let facts = HardwareFacts { vram_total: Some(gib * GIB), ram_total: Some(16 * GIB), cores: 8, cuda: true, ..Default::default() };
            let h = Hardware { preset: preset.into(), ..Hardware::default() };
            vram_note(&resolve(&h, 6, &facts), Some(&num(gb1(gib * GIB))), editor)
        };
        let small = note("automatic", 6);
        assert!(small.contains("caches shrink to 1 GB") && small.contains("(Large keeps their 2.8 GB)"), "{small}");
        for (preset, gib) in [("large", 6), ("automatic", 16)] {
            let n = note(preset, gib);
            assert!(!n.contains("shrink") && n.contains("size themselves"), "{preset} {gib} GB: {n}");
        }
    }
}
