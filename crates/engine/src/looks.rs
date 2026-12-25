//! The looks library: named settings of one effect (and, caption
//! themes) that every browser and command shares.
//!
//! The store itself (look parsing, `apply_to_group`, caption-theme looks, the user
//! store's format) lives in `effectcraft-looks` and is re-exported here under its old names. What
//! stays in the engine needs the engine: the built-in file list ([`BUILTIN_FILES`]: the
//! `include_str!` paths are relative to this crate), the settings store ([`read_store`] …), the
//! services (preset files), the renderer ([`apply_look`]) and the caption sync
//! ([`apply_theme_to_clone`]).
//!
//! - **Built-ins** are compiled in: the files under `engine/presets/looks/` listed in
//!   [`BUILTIN_FILES`] (format: `presets/looks/README.md`), plus looks built from code tables
//!   ([`builtin_looks`]: the EQ presets, `effects::audio_eq::PRESETS`).
//! - **User looks**, favourites and the recent list live in the settings store as [`LOOKS_FILE`]
//!   ([`UserStore`]). A file there that doesn't parse is never rewritten ([`store_to_edit`]).
//! - **Preset-file looks**: every `.ecpreset` in the presets folder that holds exactly one effect
//!   group is listed as a read-only look of that effect ([`preset_file_looks`]).
//!
//! Ids are stable strings, never display names: built-ins `<effect id>/<slug>`, user looks
//! `user/<n>`, preset files `file/<file stem>`.
//!
//! [`apply_to_group`] sets an existing effect instance to a look (the commands in
//! `commands/looks.rs` run it inside one undo step; the hover preview can run it on a clone).

use std::sync::OnceLock;

use effectcraft_effects::EffectSpec;
use effectcraft_project::{GroupKind, ItemId, LayerId, Project, Uid};
use effectcraft_time::Tick;

use crate::commands::{bad, layer_mut};
use crate::config::ConfigStore;
use crate::{EngineError, Result, Services};

pub use effectcraft_looks::{
    Applied, EXPORT_SIZE, LOOKS_FILE, Look, LookKind, LookParam, MAX_NAME, MAX_RECENT, PIXEL_PARAMS, PRESET_LOOK_KEY, PRESET_TAG, PX_UNIT, STATEFUL_MODES,
    STORE_VERSION, Source, THEMES_TAG, UserStore, apply_to_group, clean_name, effect_version, file_look_id, group_for_export, is_context, is_pixel_param,
    look_from_preset, needs_playback, needs_playback_in, parse_builtin_file, payload_from_group, presets_dir, slug, theme_look, validate_theme,
};

/// The built-in look files: (file name under `engine/presets/looks/`, its text). Each holds
/// `{"looks": [...]}`. Hollistic keeps the audio visualisers and the caption themes.
pub const BUILTIN_FILES: &[(&str, &str)] = &[
    // The podcast audiogram and the music-reactive backgrounds.
    ("audio_visualisers.json", include_str!("../presets/looks/audio_visualisers.json")),
    // The twelve built-in caption themes.
    ("caption_themes.json", include_str!("../presets/looks/caption_themes.json")),
    // Hollistic: the signature effects' looks (Radiant Glow, Flicker, Bokeh, Facet Trace,
    // Pin Field) left the app with the Look browser; they are test data now
    // (`tests/data/sig_looks/`, the GPU goldens and the `signature-looks` regress workflow).
];

/// Every built-in look: the [`BUILTIN_FILES`], then the code tables. A duplicate id keeps the
/// first and is logged.
pub fn builtin_looks() -> &'static [Look] {
    static LOOKS: OnceLock<Vec<Look>> = OnceLock::new();
    LOOKS.get_or_init(|| effectcraft_looks::builtin_looks_from(BUILTIN_FILES))
}

pub fn find_builtin(id: &str) -> Option<&'static Look> {
    builtin_looks().iter().find(|l| l.id == id)
}

// ---------------------------------------------------------------- settings store

/// The user store (empty without a settings store or when [`LOOKS_FILE`] doesn't parse).
pub fn read_store(cfg: Option<&dyn ConfigStore>) -> UserStore {
    cfg.and_then(|c| c.read(LOOKS_FILE)).map(|t| UserStore::parse(&t)).unwrap_or_default()
}

/// Why [`LOOKS_FILE`] can't be edited: it holds text that isn't JSON (hand-edited, cut short).
pub fn store_problem(cfg: Option<&dyn ConfigStore>) -> Option<String> {
    effectcraft_looks::problem_in(&cfg.and_then(|c| c.read(LOOKS_FILE)).unwrap_or_default())
}

/// The user store for a command that rewrites it: an error when [`LOOKS_FILE`] holds text that
/// isn't JSON, which writing would replace (the curve-presets guard).
pub fn store_to_edit(cfg: Option<&dyn ConfigStore>, c: &str) -> Result<UserStore> {
    if cfg.is_none() {
        return Err(bad(c, effectcraft_looks::NO_STORE));
    }
    if let Some(why) = store_problem(cfg) {
        return Err(bad(c, why));
    }
    Ok(read_store(cfg))
}

pub fn write_store(cfg: Option<&dyn ConfigStore>, c: &str, store: &UserStore) -> Result<()> {
    let cfg = cfg.ok_or_else(|| bad(c, effectcraft_looks::NO_STORE))?;
    let text = store.to_text().map_err(|e| EngineError::Other(format!("looks: {e}")))?;
    cfg.write(LOOKS_FILE, &text).map_err(|e| EngineError::Other(format!("cannot save looks: {e}")))
}

/// `name`, else `name 2`, `name 3`, …: the first name no user look (other than `except`) and no
/// built-in look of `effect` has (curves' `unique_name` rule).
pub fn unique_name(name: &str, effect: Option<&str>, store: &UserStore, except: Option<&str>) -> String {
    effectcraft_looks::unique_name(name, effect, builtin_looks(), store, except)
}

/// The read-only looks of the single-effect `.ecpreset` files in `dir`, by file name. Files that
/// can't be read or don't parse are logged and left out; multi-effect and property-only presets
/// aren't looks.
pub fn preset_file_looks(services: &dyn Services, dir: &str) -> Vec<Look> {
    effectcraft_looks::preset_file_looks(services.list_dir(dir), |path| services.read_file(path).map_err(|e| e.to_string()))
}

// ---------------------------------------------------------------- apply ()

/// The effect spec of an effect look (`c` names the command in the error).
pub fn effect_spec(look: &Look, c: &str) -> Result<&'static EffectSpec> {
    effectcraft_looks::effect_spec(look).map_err(|why| bad(c, why))
}

/// Set effect instance `effect_uid` on `layer` of `comp` to `look`, in `project` itself (no session,
/// no history): what `effect.applyLook` does inside its undo step, and what the hover preview and
/// the thumbnails do on a clone. `comp_time` is the comp's time the look's keys are placed from
/// (the layer time there). Errors (nothing changed): not an effect look, the instance is gone, or
/// it is another effect's.
pub fn apply_look(project: &mut Project, comp: ItemId, layer: LayerId, effect_uid: Uid, look: &Look, comp_time: Tick) -> Result<Applied> {
    const C: &str = "effect.applyLook";
    let spec = effect_spec(look, C)?;
    let (size, lt) = {
        let c = project.comp(comp).ok_or(EngineError::NoComp)?;
        let l = c.layer(layer).ok_or(EngineError::NoComp)?;
        let g = l.effects().and_then(|fx| fx.groups().find(|g| g.uid == effect_uid)).ok_or_else(|| bad(C, "the effect is gone"))?;
        let effect = match &g.kind {
            GroupKind::Effect { effect } => effect.as_str(),
            _ => g.match_id.as_str(),
        };
        if effect != spec.id {
            return Err(bad(C, format!("look `{}` is for {}, not {}", look.id, spec.name, g.name)));
        }
        (effectcraft_render::effect_bounds(project, c, l).0, l.layer_time(comp_time))
    };
    let g = layer_mut(project, comp, layer)?.props.find_group_mut(effect_uid).ok_or_else(|| bad(C, "the effect is gone"))?;
    Ok(apply_to_group(g, spec, look, size, lt))
}

/// Set the caption track `track` of `comp` to the caption theme look `look`, in `project` itself
/// (no session, no history), then re-sync the comp's caption layers on it as `Session::edit` does
/// after `captions.applyTheme` (the caption layers' fills follow the theme; C-19). The track keeps
/// its copy of a library theme it already has, else gets one under a free key.
pub fn apply_theme_to_clone(project: &mut Project, comp: ItemId, track: u64, look: &Look) -> Result<()> {
    const C: &str = "captions.applyTheme";
    let before = project.clone();
    let mut theme = look.caption_theme().map_err(|why| bad(C, why))?;
    theme.library_id = Some(look.id.clone());
    theme.modified = false;
    let t =
        project.comp_mut(comp).and_then(|c| c.captions.as_mut()).and_then(|c| c.track_mut(track)).ok_or_else(|| bad(C, format!("no caption track {track}")))?;
    let key = match t.themes.iter().find(|(_, x)| x.library_id.as_deref() == Some(look.id.as_str())).map(|(k, _)| k.clone()) {
        Some(k) => k,
        None => {
            let key = (1u32..)
                .map(|n| if n == 1 { look.id.clone() } else { format!("{}-{n}", look.id) })
                .find(|k| !t.themes.contains_key(k))
                .unwrap_or_else(|| look.id.clone());
            t.themes.insert(key.clone(), theme);
            key
        }
    };
    t.theme = key;
    effectcraft_captions::sync::sync_comp(&before, project, comp, effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false });
    // The clip fades the captions bake follow the theme's In / Out (the edit's sequence sync).
    effectcraft_project::edit_sequence::sync_with(&before, project, Some(&crate::commands::edit_tracks::transition_effect));
    Ok(())
}

// ---------------------------------------------------------------- caption themes ()

/// Every caption-theme look: the built-ins, then the user's.
pub fn caption_theme_looks(cfg: Option<&dyn ConfigStore>) -> Vec<Look> {
    let mut v: Vec<Look> = builtin_looks().iter().filter(|l| l.kind == LookKind::CaptionTheme).cloned().collect();
    v.extend(read_store(cfg).looks.into_iter().filter(|l| l.kind == LookKind::CaptionTheme));
    v
}

/// The caption-theme look with `id`.
pub fn find_caption_theme(cfg: Option<&dyn ConfigStore>, id: &str) -> Option<Look> {
    if let Some(l) = find_builtin(id).filter(|l| l.kind == LookKind::CaptionTheme) {
        return Some(l.clone());
    }
    read_store(cfg).looks.into_iter().find(|l| l.kind == LookKind::CaptionTheme && l.id == id)
}
