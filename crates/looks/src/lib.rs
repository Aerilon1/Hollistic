//! The looks store (moved out of `engine/src/looks.rs`; the engine keeps the built-in
//! file list, the settings-store and `Session` shims and re-exports these items under their old
//! names). Pure: no settings store, no session, no renderer.
//!
//! - **Built-ins** come from files the caller lists ([`builtin_looks_from`]; format:
//!   `engine/presets/looks/README.md`), plus looks built from code tables (the EQ presets,
//!   `effects::audio_eq::PRESETS`).
//! - **User looks**, favourites and the recent list live in the settings store as [`LOOKS_FILE`]
//!   ([`UserStore`]). A file there that doesn't parse is never rewritten ([`problem_in`]).
//! - **Preset-file looks**: every `.ecpreset` that holds exactly one effect group is a read-only
//!   look of that effect ([`preset_file_looks`]).
//!
//! Ids are stable strings, never display names: built-ins `<effect id>/<slug>`, user looks
//! `user/<n>`, preset files `file/<file stem>`.
//!
//! [`apply_to_group`] sets an existing effect instance to a look (the commands in
//! `engine/src/commands/looks.rs` run it inside one undo step; the hover preview can run it on
//! a clone).

use std::collections::BTreeSet;

use effectcraft_effects::{EffectSpec, ParamSpec};
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::caption_theme::{CaptionTheme, Fill};
use effectcraft_project::{Expression, GroupKind, ParamUi, PropGroup};
use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// The user looks' file in the settings store.
pub const LOOKS_FILE: &str = "looks.json";
/// [`LOOKS_FILE`]'s format version.
pub const STORE_VERSION: u32 = 1;
/// Longest look name (characters).
pub const MAX_NAME: usize = 64;
/// Most ids kept in the recent list.
pub const MAX_RECENT: usize = 20;
/// The layer size an exported look's effect group is made for (its points are in pixels there).
pub const EXPORT_SIZE: [f64; 2] = [1920.0, 1080.0];
/// The `.ecpreset` format tag (`commands/animation.rs`' `PRESET_TAG`, private to the commands).
pub const PRESET_TAG: &str = "effectcraftAnimationPreset";
/// `.ecpreset` key that carries the look itself next to its effect group, so an exported look
/// imports back unchanged (`anim.applyPreset` ignores it).
pub const PRESET_LOOK_KEY: &str = "look";

/// What a look styles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LookKind {
    /// Settings of one effect.
    #[default]
    EffectLook,
    /// A caption theme.
    CaptionTheme,
}

impl LookKind {
    pub fn as_str(self) -> &'static str {
        match self {
            LookKind::EffectLook => "effectLook",
            LookKind::CaptionTheme => "captionTheme",
        }
    }
    pub fn parse(s: &str) -> Option<LookKind> {
        match s {
            "effectLook" => Some(LookKind::EffectLook),
            "captionTheme" => Some(LookKind::CaptionTheme),
            _ => None,
        }
    }
}

/// Where a look comes from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Source {
    /// Compiled in (read-only).
    BuiltIn,
    /// The user's own, in [`LOOKS_FILE`].
    #[default]
    User,
    /// A single-effect `.ecpreset` in the presets folder (read-only), by its path.
    PresetFile(String),
}

impl Source {
    pub fn as_str(&self) -> &'static str {
        match self {
            Source::BuiltIn => "builtIn",
            Source::User => "user",
            Source::PresetFile(_) => "presetFile",
        }
    }
    pub fn read_only(&self) -> bool {
        !matches!(self, Source::User)
    }
}

/// One look.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub id: String,
    pub kind: LookKind,
    pub name: String,
    pub tags: Vec<String>,
    /// The effect's match id (effect looks).
    pub effect: Option<String>,
    /// The effect's look version when the look was made.
    pub version: u32,
    /// `{params: [{path, value, keys?, expression?}], keep?: [param id], absolutePoints?: bool}`.
    pub payload: Value,
    pub source: Source,
}

/// The keys of a look's JSON form that are its own fields; every other key is payload.
const LOOK_FIELDS: &[&str] = &["id", "kind", "name", "tags", "effect", "version"];

impl Look {
    /// A look from its JSON form (flat: the fields and the payload's keys side by side, as in
    /// `presets/looks/README.md`). `None` without an id or a name, or with an unknown kind.
    pub fn from_json(v: &Value, source: Source) -> Option<Look> {
        let o = v.as_object()?;
        let id = o.get("id")?.as_str()?.trim().to_string();
        let name = o.get("name")?.as_str()?.trim().to_string();
        if id.is_empty() || name.is_empty() {
            return None;
        }
        let kind = match o.get("kind") {
            None | Some(Value::Null) => LookKind::EffectLook,
            Some(k) => LookKind::parse(k.as_str()?)?,
        };
        let tags = o.get("tags").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
        let effect = o.get("effect").and_then(Value::as_str).map(str::to_string);
        // Without a version: written for the effect as it is now.
        let version =
            o.get("version").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or_else(|| effect.as_deref().map_or(1, effect_version));
        let payload: Map<String, Value> = o.iter().filter(|(k, _)| !LOOK_FIELDS.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        Some(Look { id, kind, name, tags, effect, version, payload: Value::Object(payload), source })
    }

    /// The look's JSON form (without its source).
    pub fn to_json(&self) -> Value {
        let mut o = Map::new();
        o.insert("id".into(), json!(self.id));
        o.insert("kind".into(), json!(self.kind.as_str()));
        o.insert("name".into(), json!(self.name));
        o.insert("tags".into(), json!(self.tags));
        o.insert("effect".into(), json!(self.effect));
        o.insert("version".into(), json!(self.version));
        if let Some(p) = self.payload.as_object() {
            for (k, v) in p {
                if !LOOK_FIELDS.contains(&k.as_str()) {
                    o.insert(k.clone(), v.clone());
                }
            }
        }
        Value::Object(o)
    }

    /// The params the look sets (entries that don't parse are left out).
    pub fn params(&self) -> Vec<LookParam> {
        self.payload["params"].as_array().map(|a| a.iter().filter_map(|v| serde_json::from_value(v.clone()).ok()).collect()).unwrap_or_default()
    }

    /// The param ids the look leaves alone besides the context params.
    pub fn keep(&self) -> BTreeSet<String> {
        self.payload["keep"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default()
    }

    /// Whether the look's points are pixels (made from an `.ecpreset` effect group) instead of
    /// fractions of the layer size.
    pub fn absolute_points(&self) -> bool {
        self.payload["absolutePoints"].as_bool().unwrap_or(false)
    }

    /// The layer height (px) the look's `unit: "px"` params are written for
    /// (`referenceHeight`); `None` (a look made in earlier versions) applies them as written.
    pub fn reference_height(&self) -> Option<f64> {
        self.payload["referenceHeight"].as_f64().filter(|h| h.is_finite() && *h > 0.0)
    }

    /// The caption theme of a [`LookKind::CaptionTheme`] look (its payload's
    /// `theme`), named after the look. `Err` says why a look isn't one.
    pub fn caption_theme(&self) -> std::result::Result<CaptionTheme, String> {
        if self.kind != LookKind::CaptionTheme {
            return Err(format!("`{}` is a {}, not a caption theme", self.id, self.kind.as_str()));
        }
        let v = self.payload.get("theme").filter(|v| v.is_object()).ok_or_else(|| format!("caption theme `{}` has no `theme`", self.id))?;
        let mut t: CaptionTheme = serde_json::from_value(v.clone()).map_err(|e| format!("caption theme `{}`: {e}", self.id))?;
        t.migrate_past();
        t.name = self.name.clone();
        validate_theme(&t).map_err(|why| format!("caption theme `{}`: {why}", self.id))?;
        Ok(t)
    }
}

/// One parameter of a look: its id inside the effect, value, keys (times relative to the look's
/// start) and expression.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LookParam {
    pub path: String,
    pub value: KV,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<Keyframe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<Expression>,
    /// `"px"`: the value (and its keys) are pixels at the look's `referenceHeight`
    /// and scale with the layer's height when the look is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl LookParam {
    /// Whether the value is pixel-sized (`unit: "px"`).
    pub fn is_px(&self) -> bool {
        self.unit.as_deref() == Some(PX_UNIT)
    }
}

/// [`LookParam::unit`] of a pixel-sized value.
pub const PX_UNIT: &str = "px";

/// The pixel-sized parameters of the effects whose looks ship with the app, as
/// (effect id, parameter id): a saved look marks them `unit: "px"`. Any other effect's
/// `ParamUi::Pixels` parameter is marked too ([`is_pixel_param`]).
pub const PIXEL_PARAMS: &[(&str, &str)] = &[
    ("ec.stylize.radiantglow", "radius"),
    ("ec.blur.bokeh", "radius"),
    ("ec.stylize.flicker", "targets/blur"),
    ("ec.stylize.flicker", "targets/jitter"),
    ("ec.stylize.flicker", "spatial/regionScale"),
    ("ec.stylize.facettrace", "stroke/width"),
    ("ec.stylize.facettrace", "stroke/points"),
    ("ec.stylize.facettrace", "motion/jitter"),
    ("ec.stylize.facettrace", "shatter/force"),
    ("ec.stylize.facettrace", "shatter/gravity"),
    // Pin Field 3D's (px) rows, as its built-in looks mark them.
    ("ec.generate.pinfield", "height"),
    ("ec.generate.pinfield", "smoothing"),
    ("ec.generate.pinfield", "baseOffset"),
    ("ec.generate.pinfield", "noise"),
    ("ec.generate.pinfield", "lineWidth"),
    ("ec.generate.pinfield", "pointSize"),
    ("ec.generate.pinfield", "glowRadius"),
    // The audio visualisers' sizes, as the audiogram and music-reactive looks mark them.
    ("ec.generate.audiowaveform", "maximumHeight"),
    ("ec.generate.audiowaveform", "thickness"),
    ("ec.generate.audiospectrum", "maximumHeight"),
    ("ec.generate.audiospectrum", "thickness"),
    ("ec.generate.smoothspectrum", "radius"),
    ("ec.generate.smoothspectrum", "maximumHeight"),
    ("ec.generate.smoothspectrum", "minimumHeight"),
    ("ec.generate.smoothspectrum", "lineThickness"),
    ("ec.generate.smoothspectrum", "edgeSoftness"),
];

/// Whether parameter `ps` of effect `spec` is sized in layer pixels.
pub fn is_pixel_param(spec: &EffectSpec, ps: &ParamSpec) -> bool {
    matches!(ps.ui, ParamUi::Pixels) || PIXEL_PARAMS.contains(&(spec.id, ps.id))
}

/// The effects that had a depth Model popup (the Limbo rows
/// deleted): Pin Field 3D's looks stay at version 2 (its depth group went with Hollistic's AI
/// depth effects).
const DEPTH_MODEL_EFFECTS: [&str; 1] = [effectcraft_effects::pinfield::ID];

/// The look version of an effect's parameters (a constant per effect; 1 for every effect but
/// Flow Retime and the depth effects). Flow Retime is 2 since its Neural
/// Model list lost ten RIFE versions; the depth effects
/// ([`DEPTH_MODEL_EFFECTS`]) are 2 since their Model list lost Limbo: a look of version 1 is read
/// through the old list ([`upgrade_params`]).
/// AI Restore and AI Upscale are 2 since their Model lists lost the models without
/// weights.
pub fn effect_version(effect: &str) -> u32 {
    if effect == effectcraft_effects::flow_retime::ID || DEPTH_MODEL_EFFECTS.contains(&effect) || AI_MODEL_EFFECTS.contains(&effect) { 2 } else { 1 }
}

/// The effects whose Model popup lost rows in look version 2.
const AI_MODEL_EFFECTS: &[&str] = &[effectcraft_effects::ai_filters::RESTORE_ID, effectcraft_effects::ai_upscale::ID];

/// A look made at an older look version of `spec` has its popup indices
/// read as they are now (a look stores an index without its label): Flow Retime before 2, the
/// 13-model Neural Model list; the depth effects before 2, the
/// 12-model list with Limbo.
fn upgrade_params(spec: &EffectSpec, version: u32, params: &mut [LookParam]) {
    use effectcraft_effects::flow_retime;
    if version >= 2 {
        return;
    }
    let (pid, remap): (&str, &dyn Fn(u32) -> u32) = if spec.id == flow_retime::ID {
        ("neuralModel", &flow_retime::old_neural_index)
    } else if spec.id == effectcraft_effects::ai_filters::RESTORE_ID {
        ("model", &effectcraft_effects::ai_filters::old_model_index)
    } else if spec.id == effectcraft_effects::ai_upscale::ID {
        ("model", &effectcraft_effects::ai_upscale::old_model_index)
    } else {
        return;
    };
    let fix = |v: &mut KV| {
        if let KV::Enum(i) = v {
            *i = remap(*i);
        }
    };
    for p in params.iter_mut().filter(|p| p.path == pid) {
        fix(&mut p.value);
        for k in &mut p.keys {
            fix(&mut k.value);
        }
    }
}

// ---------------------------------------------------------------- built-ins

/// `voiceLowRolloff` → `voice-low-rolloff`.
pub fn slug(id: &str) -> String {
    let mut out = String::new();
    for c in id.chars() {
        if c.is_ascii_uppercase() {
            if !out.is_empty() && !out.ends_with('-') {
                out.push('-');
            }
            out.push(c.to_ascii_lowercase());
        } else if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// The looks in one built-in file's text (`{"looks": [...]}`); entries that don't parse are
/// logged and left out.
pub fn parse_builtin_file(file: &str, text: &str) -> Vec<Look> {
    let doc: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            log::warn!("built-in looks {file}: {e}");
            return vec![];
        }
    };
    let mut out = vec![];
    for (i, v) in doc["looks"].as_array().map(Vec::as_slice).unwrap_or_default().iter().enumerate() {
        match Look::from_json(v, Source::BuiltIn) {
            // A caption theme that doesn't build is logged and left out.
            Some(l) if l.kind == LookKind::CaptionTheme => match l.caption_theme() {
                Ok(_) => out.push(l),
                Err(why) => log::warn!("built-in looks {file}: entry {i}: {why}"),
            },
            Some(l) => out.push(l),
            None => log::warn!("built-in looks {file}: entry {i} is not a look"),
        }
    }
    out
}

/// The EQ presets (`effects::audio_eq::PRESETS`) as looks of `ec.audio.eq`.
fn eq_looks() -> Vec<Look> {
    use effectcraft_effects::audio_eq;
    audio_eq::PRESETS
        .iter()
        .map(|pr| {
            let params: Vec<Value> = audio_eq::preset_values(pr).into_iter().map(|(id, v)| json!({"path": id, "value": v})).collect();
            Look {
                id: format!("{}/{}", audio_eq::ID, slug(pr.id)),
                kind: LookKind::EffectLook,
                name: pr.name.to_string(),
                tags: vec!["audio".into(), "eq".into()],
                effect: Some(audio_eq::ID.to_string()),
                version: effect_version(audio_eq::ID),
                payload: json!({"params": params}),
                source: Source::BuiltIn,
            }
        })
        .collect()
}

/// Every built-in look: the looks of `files` ((file name, text) rows, each `{"looks": [...]}`),
/// then the code tables. A duplicate id keeps the first and is logged.
pub fn builtin_looks_from(files: &[(&str, &str)]) -> Vec<Look> {
    let mut out: Vec<Look> = vec![];
    let all = files.iter().flat_map(|(file, text)| parse_builtin_file(file, text)).chain(eq_looks());
    for l in all {
        if out.iter().any(|o| o.id == l.id) {
            log::warn!("built-in look {} is defined twice; the first is kept", l.id);
            continue;
        }
        out.push(l);
    }
    out
}

// ---------------------------------------------------------------- user store

/// [`LOOKS_FILE`]: the user's looks, favourite ids and recently applied ids (newest first).
#[derive(Clone, Debug, PartialEq)]
pub struct UserStore {
    pub looks: Vec<Look>,
    pub favourites: Vec<String>,
    pub recent: Vec<String>,
    /// The next `user/<n>` number.
    pub next: u64,
    /// `hoverPreview`: hovering a look shows it in the viewer (on unless turned
    /// off; `looks.setOption`).
    pub hover_preview: bool,
}

impl Default for UserStore {
    fn default() -> Self {
        UserStore { looks: vec![], favourites: vec![], recent: vec![], next: 0, hover_preview: true }
    }
}

impl UserStore {
    /// The store in `text` (entries that don't parse are left out; empty or unreadable text is
    /// an empty store).
    pub fn parse(text: &str) -> UserStore {
        let body = text.trim_start_matches('\u{feff}').trim();
        let Ok(doc) = serde_json::from_str::<Value>(body) else { return UserStore::default() };
        let ids = |k: &str| -> Vec<String> { doc[k].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default() };
        let mut looks: Vec<Look> = vec![];
        for v in doc["looks"].as_array().map(Vec::as_slice).unwrap_or_default() {
            if let Some(l) = Look::from_json(v, Source::User).filter(|l| l.id.starts_with("user/"))
                && !looks.iter().any(|o| o.id == l.id)
            {
                looks.push(l);
            }
        }
        // `hoverPreview` is on unless the file says otherwise.
        let hover_preview = doc["hoverPreview"].as_bool().unwrap_or(true);
        UserStore { looks, favourites: ids("favourites"), recent: ids("recent"), next: doc["next"].as_u64().unwrap_or(1), hover_preview }
    }

    /// The store's file text; `Err` is the serializer's message.
    pub fn to_text(&self) -> std::result::Result<String, String> {
        serde_json::to_string_pretty(&self.to_json()).map_err(|e| e.to_string())
    }

    pub fn to_json(&self) -> Value {
        json!({
            "version": STORE_VERSION,
            "looks": self.looks.iter().map(Look::to_json).collect::<Vec<_>>(),
            "favourites": self.favourites,
            "recent": self.recent,
            "next": self.next,
            "hoverPreview": self.hover_preview,
        })
    }

    /// A new `user/<n>` id no user look has.
    pub fn new_id(&mut self) -> String {
        let mut n = self.next.max(1);
        while self.looks.iter().any(|l| l.id == format!("user/{n}")) {
            n = n.saturating_add(1);
        }
        self.next = n.saturating_add(1);
        format!("user/{n}")
    }

    /// Put `id` first in the recent list.
    pub fn touch_recent(&mut self, id: &str) {
        self.recent.retain(|r| r != id);
        self.recent.insert(0, id.to_string());
        self.recent.truncate(MAX_RECENT);
    }

    /// Forget `id` (a deleted look) in the favourites and recent lists.
    pub fn forget(&mut self, id: &str) {
        self.favourites.retain(|f| f != id);
        self.recent.retain(|r| r != id);
    }
}

/// The message for a [`LOOKS_FILE`] that can't be edited because there is no settings store.
pub const NO_STORE: &str = "there is no settings store to keep looks in";

/// Why the text of [`LOOKS_FILE`] can't be edited: it is text that isn't JSON (hand-edited, cut
/// short). `None` for an empty or valid file.
pub fn problem_in(text: &str) -> Option<String> {
    let body = text.trim_start_matches('\u{feff}').trim();
    (!body.is_empty() && serde_json::from_str::<Value>(body).is_err())
        .then(|| format!("{LOOKS_FILE} in the settings folder is not valid JSON; fix or remove it first (it is left as it is)"))
}

/// A usable look name: trimmed, no control characters, at most [`MAX_NAME`] characters.
pub fn clean_name(name: &str) -> Option<String> {
    let n: String = name.trim().chars().filter(|c| !c.is_control()).take(MAX_NAME).collect();
    let n = n.trim().to_string();
    (!n.is_empty()).then_some(n)
}

/// `name`, else `name 2`, `name 3`, …: the first name no user look (other than `except`) and no
/// look of `effect` in `builtins` has (curves' `unique_name` rule).
pub fn unique_name(name: &str, effect: Option<&str>, builtins: &[Look], store: &UserStore, except: Option<&str>) -> String {
    let free = |n: &str| {
        !builtins.iter().any(|l| l.effect.as_deref() == effect && l.name.eq_ignore_ascii_case(n))
            && !store.looks.iter().any(|l| Some(l.id.as_str()) != except && l.name.eq_ignore_ascii_case(n))
    };
    if free(name) {
        return name.to_string();
    }
    for k in 2..10_000 {
        let suffix = format!(" {k}");
        let stem: String = name.chars().take(MAX_NAME.saturating_sub(suffix.chars().count())).collect();
        let n = format!("{}{suffix}", stem.trim_end());
        if free(&n) {
            return n;
        }
    }
    name.to_string()
}

// ---------------------------------------------------------------- preset files

/// The user's presets folder: `$EC_PRESETS_DIR`, else `~/Documents/Hollistic/Presets` (the
/// engine's own copy of Effects & Presets' rule, `ui-egui/src/panels/effects_presets.rs`).
pub fn presets_dir() -> Option<String> {
    if let Ok(d) = std::env::var("EC_PRESETS_DIR") {
        return Some(d);
    }
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()?;
    Some(std::path::Path::new(&home).join("Documents").join("Hollistic").join("Presets").to_string_lossy().to_string())
}

/// `file/<stem>` for an `.ecpreset` path.
pub fn file_look_id(path: &str) -> String {
    let stem = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    format!("file/{stem}")
}

/// The look an `.ecpreset` document holds: its embedded look ([`PRESET_LOOK_KEY`], written by
/// `looks.export`), else its one effect group. An error (why) for a preset that isn't one effect.
pub fn look_from_preset(doc: &Value, id: &str, fallback_name: &str, source: Source) -> std::result::Result<Look, String> {
    if doc.get(PRESET_TAG).is_none() {
        return Err("not an Hollistic animation preset".into());
    }
    let effects = doc["effects"].as_array().map(Vec::as_slice).unwrap_or_default();
    let props = doc["properties"].as_array().map(Vec::len).unwrap_or(0);
    if effects.len() != 1 || props != 0 {
        return Err(format!("holds {} effect(s) and {props} other propert(ies); a look is exactly one effect", effects.len()));
    }
    let name = doc["name"].as_str().map(str::trim).filter(|n| !n.is_empty()).unwrap_or(fallback_name).to_string();
    if let Some(mut l) = doc.get(PRESET_LOOK_KEY).and_then(|v| Look::from_json(v, source.clone())) {
        l.id = id.to_string();
        l.name = name;
        l.source = source;
        return Ok(l);
    }
    let mut g: PropGroup = effects.first().and_then(|v| serde_json::from_value(v.clone()).ok()).ok_or("its effect group doesn't parse")?;
    let effect = match &g.kind {
        GroupKind::Effect { effect } => effect.clone(),
        _ => g.match_id.clone(),
    };
    let spec = effectcraft_effects::find(&effect).ok_or_else(|| format!("unknown effect `{effect}`"))?;
    // A group saved before a popup's options changed (Flow Retime's Neural
    // Model) holds the old indices: its popups read by their saved labels, as a project's do
    // when it opens.
    let mut up = g.clone();
    let mut next = 1;
    effectcraft_effects::migrate::upgrade_instance(spec, &mut up, &mut effectcraft_project::build::Ids(&mut next), EXPORT_SIZE);
    for ps in spec.params.iter().filter(|ps| matches!(ps.ui, ParamUi::Popup { .. })) {
        if let (Some(pr), Some(new)) = (g.prop_mut(ps.id), up.prop(ps.id)) {
            pr.value = new.value.clone();
            pr.keys = new.keys.clone();
        }
    }
    Ok(Look {
        id: id.to_string(),
        kind: LookKind::EffectLook,
        name,
        tags: vec![],
        effect: Some(spec.id.to_string()),
        version: effect_version(spec.id),
        payload: payload_from_group(&g, spec, None),
        source,
    })
}

/// The read-only looks of the single-effect `.ecpreset` files among `listing` (paths), by file name;
/// `read` gives a file's bytes (`Err` = why not). Files that can't be read or don't parse are logged
/// and left out; multi-effect and property-only presets aren't looks.
pub fn preset_file_looks(listing: Vec<String>, mut read: impl FnMut(&str) -> std::result::Result<Vec<u8>, String>) -> Vec<Look> {
    let mut files: Vec<String> =
        listing.into_iter().filter(|p| std::path::Path::new(p).extension().is_some_and(|x| x.eq_ignore_ascii_case("ecpreset"))).collect();
    files.sort_by_key(|p| p.to_lowercase());
    let mut out: Vec<Look> = vec![];
    for path in files {
        let doc = match read(&path).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string())) {
            Ok(d) => d,
            Err(e) => {
                log::warn!("looks: skipped preset {path}: {e}");
                continue;
            }
        };
        let id = file_look_id(&path);
        if out.iter().any(|l| l.id == id) {
            continue;
        }
        let stem = id.trim_start_matches("file/").to_string();
        match look_from_preset(&doc, &id, &stem, Source::PresetFile(path.clone())) {
            Ok(l) => out.push(l),
            Err(why) => log::debug!("looks: preset {path} is not a look: {why}"),
        }
    }
    out
}

// ---------------------------------------------------------------- apply / save

/// Whether `ps` is a context parameter a look never touches: a layer, mask, path or hidden
/// parameter, a layer parameter's source choice, or one the look lists in `keep`.
pub fn is_context(spec: &EffectSpec, ps: &ParamSpec, keep: &BTreeSet<String>) -> bool {
    matches!(ps.ui, ParamUi::Layer | ParamUi::Mask | ParamUi::Path | ParamUi::Hidden)
        || keep.contains(ps.id)
        || spec.params.iter().any(|q| matches!(q.ui, ParamUi::Layer) && effectcraft_effects::layer_source_id(q.id) == ps.id)
        || ps.id == effectcraft_project::mix_heard::PARAM // What a visualiser listens to, like its Audio Layer
}

fn is_context_ui(ui: &ParamUi) -> bool {
    matches!(ui, ParamUi::Layer | ParamUi::Mask | ParamUi::Path | ParamUi::Hidden)
}

/// A point value scaled by `f` per axis (x, y; a 3D point's z stays).
fn scale_point(ui: &ParamUi, v: &KV, f: [f64; 2]) -> KV {
    match (ui, v) {
        (ParamUi::Point | ParamUi::Point3, KV::Vec2([x, y])) => KV::Vec2([x * f[0], y * f[1]]),
        (ParamUi::Point | ParamUi::Point3, KV::Vec3([x, y, z])) => KV::Vec3([x * f[0], y * f[1], *z]),
        _ => v.clone(),
    }
}

fn scale_key(ui: &ParamUi, k: &mut Keyframe, f: [f64; 2]) {
    if !matches!(ui, ParamUi::Point | ParamUi::Point3) {
        return;
    }
    k.value = scale_point(ui, &k.value, f);
    for t in [&mut k.spatial_in, &mut k.spatial_out] {
        t[0] *= f[0];
        t[1] *= f[1];
    }
}

/// A pixel-sized value scaled by `f` (a scalar, or a 2D / 3D vector that isn't a
/// point: points follow the layer size on their own).
fn scale_px(ui: &ParamUi, v: &KV, f: f64) -> KV {
    if matches!(ui, ParamUi::Point | ParamUi::Point3) {
        return v.clone();
    }
    match v {
        KV::Scalar(x) => KV::Scalar(x * f),
        KV::Vec2([x, y]) => KV::Vec2([x * f, y * f]),
        KV::Vec3([x, y, z]) => KV::Vec3([x * f, y * f, z * f]),
        _ => v.clone(),
    }
}

/// A key of a pixel-sized parameter scaled by `f` (its value and its temporal
/// ease speeds, which are in units per second).
fn scale_px_key(ui: &ParamUi, k: &mut Keyframe, f: f64) {
    k.value = scale_px(ui, &k.value, f);
    for e in k.in_ease.iter_mut().chain(k.out_ease.iter_mut()) {
        e.speed *= f;
    }
}

/// A usable layer size (no zero axis).
fn safe_size(size: [f64; 2]) -> [f64; 2] {
    [if size[0].abs() > 1e-9 { size[0] } else { 1.0 }, if size[1].abs() > 1e-9 { size[1] } else { 1.0 }]
}

/// Whether `v` fits parameter `ui` whose current value is `current`: the same kind, and a popup
/// index inside the option list.
fn fits(ui: &ParamUi, current: &KV, v: &KV) -> bool {
    if std::mem::discriminant(current) != std::mem::discriminant(v) {
        return false;
    }
    match (ui, v) {
        (ParamUi::Popup { options }, KV::Enum(i)) => usize::try_from(*i).is_ok_and(|i| i < options.len()),
        _ => true,
    }
}

/// What [`apply_to_group`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    /// Params set from the look.
    pub set: usize,
    /// Look params left out (unknown, context, a value of the wrong kind, a popup index past the
    /// option list), by path.
    pub skipped: Vec<String>,
}

/// Set effect instance `g` (an instance of `spec` on a layer of `size`) to `look` at layer time
/// `lt`: every non-context parameter goes back to its default (keys and expression removed),
/// then the look's values, keys (relative to `lt`) and expressions are set, so the result never
/// depends on what was set before. Context parameters are kept.
pub fn apply_to_group(g: &mut PropGroup, spec: &EffectSpec, look: &Look, size: [f64; 2], lt: Tick) -> Applied {
    let keep = look.keep();
    let size = safe_size(size);
    let to_px = if look.absolute_points() { [1.0, 1.0] } else { size };
    // pixel-sized params follow the layer's height from the look's reference.
    let px = look.reference_height().map_or(1.0, |r| size[1] / r);
    let mut params = look.params();
    upgrade_params(spec, look.version, &mut params);
    let mut out = Applied::default();
    // Unparsable entries are reported too.
    let parsed: BTreeSet<String> = params.iter().map(|p| p.path.clone()).collect();
    for v in look.payload["params"].as_array().map(Vec::as_slice).unwrap_or_default() {
        if let Some(path) = v["path"].as_str()
            && !parsed.contains(path)
        {
            out.skipped.push(path.to_string());
        }
    }
    for ps in &spec.params {
        let named = params.iter().position(|p| p.path == ps.id).map(|i| params.remove(i));
        if is_context(spec, ps, &keep) {
            if let Some(n) = named {
                out.skipped.push(n.path);
            }
            continue;
        }
        let Some(pr) = g.prop_mut(ps.id) else {
            if let Some(n) = named {
                out.skipped.push(n.path);
            }
            continue;
        };
        pr.keys.clear();
        pr.expr = None;
        pr.value = effectcraft_effects::default_value(ps, size);
        if let Some(n) = named {
            if set_prop(pr, &ps.ui, &n, to_px, px, lt) {
                out.set += 1;
            } else {
                out.skipped.push(n.path);
            }
        }
    }
    // Params that aren't in the spec (an effect's dynamic groups): set by match path inside the
    // instance, as `anim.applyPreset` does for properties (`commands/animation.rs`).
    for n in params {
        match g.prop_mut(&n.path) {
            Some(pr) if !is_context_ui(&pr.ui) => {
                let ui = pr.ui.clone();
                let current = pr.value.clone();
                if fits(&ui, &current, &n.value) {
                    pr.keys.clear();
                    pr.expr = None;
                    if set_prop(pr, &ui, &n, to_px, px, lt) {
                        out.set += 1;
                        continue;
                    }
                }
                out.skipped.push(n.path);
            }
            _ => out.skipped.push(n.path),
        }
    }
    out
}

/// Set `pr` (already at its default) to look param `n`; false (nothing changed) when its value
/// or a key's value doesn't fit.
fn set_prop(pr: &mut effectcraft_project::Property, ui: &ParamUi, n: &LookParam, to_px: [f64; 2], px: f64, lt: Tick) -> bool {
    if !fits(ui, &pr.value, &n.value) || n.keys.iter().any(|k| !fits(ui, &pr.value, &k.value)) {
        return false;
    }
    let px = if n.is_px() { px } else { 1.0 };
    pr.value = scale_px(ui, &scale_point(ui, &n.value, to_px), px);
    pr.keys = n
        .keys
        .iter()
        .cloned()
        .map(|mut k| {
            k.time += lt;
            scale_key(ui, &mut k, to_px);
            scale_px_key(ui, &mut k, px);
            k
        })
        .collect();
    pr.keys.sort_by_key(|k| k.time);
    pr.expr = n.expression.clone();
    true
}

/// A look payload from effect instance `g` (an instance of `spec`): every non-context parameter's
/// value, keys (relative to the earliest key) and expression. With `size`, points are stored as
/// fractions of it; without, as pixels (`absolutePoints`).
pub fn payload_from_group(g: &PropGroup, spec: &EffectSpec, size: Option<[f64; 2]>) -> Value {
    let keep = BTreeSet::new();
    let props: Vec<(&ParamSpec, &effectcraft_project::Property)> =
        spec.params.iter().filter(|ps| !is_context(spec, ps, &keep)).filter_map(|ps| g.prop(ps.id).map(|pr| (ps, pr))).collect();
    let first = props.iter().flat_map(|(_, pr)| pr.keys.iter().map(|k| k.time)).min().unwrap_or(Tick::ZERO);
    let f = match size {
        Some(s) => {
            let s = safe_size(s);
            [1.0 / s[0], 1.0 / s[1]]
        }
        None => [1.0, 1.0],
    };
    // pixel-sized params are marked, so the look scales when it is applied to a
    // layer of another height (only with `size`: an `absolutePoints` look is pixels as they are).
    let px_unit = |ps: &ParamSpec| {
        size.is_some() && is_pixel_param(spec, ps) && matches!(g.prop(ps.id).map(|pr| &pr.value), Some(KV::Scalar(_) | KV::Vec2(_) | KV::Vec3(_)))
    };
    let params: Vec<Value> = props
        .iter()
        .filter_map(|(ps, pr)| {
            let lp = LookParam {
                path: ps.id.to_string(),
                value: scale_point(&ps.ui, &pr.value, f),
                keys: pr
                    .keys
                    .iter()
                    .cloned()
                    .map(|mut k| {
                        k.time -= first;
                        scale_key(&ps.ui, &mut k, f);
                        k
                    })
                    .collect(),
                expression: pr.expr.clone(),
                unit: px_unit(ps).then(|| PX_UNIT.to_string()),
            };
            serde_json::to_value(lp).ok()
        })
        .collect();
    match size {
        // A look with pixel-sized params records the height it was made on.
        Some(s) if props.iter().any(|(ps, _)| px_unit(ps)) => json!({"params": params, "referenceHeight": safe_size(s)[1]}),
        Some(_) => json!({"params": params}),
        None => json!({"params": params, "absolutePoints": true}),
    }
}

/// An effect group of `spec` set to `look` on a layer of [`EXPORT_SIZE`] (uids from 1; the
/// `.ecpreset` reader reassigns them).
pub fn group_for_export(spec: &EffectSpec, look: &Look) -> PropGroup {
    let mut next = 1;
    let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, EXPORT_SIZE);
    apply_to_group(&mut g, spec, look, EXPORT_SIZE, Tick::ZERO);
    g
}

// ---------------------------------------------------------------- the effect of a look ()

/// The effect spec of an effect look; `Err` says why it has none.
pub fn effect_spec(look: &Look) -> std::result::Result<&'static EffectSpec, String> {
    if look.kind != LookKind::EffectLook {
        return Err(format!("`{}` is a {}, not an effect look", look.id, look.kind.as_str()));
    }
    let id = look.effect.as_deref().ok_or_else(|| format!("look `{}` names no effect", look.id))?;
    effectcraft_effects::find(id).ok_or_else(|| format!("look `{}`: unknown effect `{id}`", look.id))
}

/// Effect modes that make a frame depend on the frames before it (a simulation that has to run
/// from its start), as (effect id, parameter id, the popup indices that do): a look that sets one
/// can't be shown from a single frame. Empty today (Jolt reads other times but is a pure function
/// of the time, so it renders alone); Vapor Trail's fluid mode joins it.
pub const STATEFUL_MODES: &[(&str, &str, &[i64])] = &[];

/// Whether `look` can't be shown live from one frame (its effect is in
/// [`effectcraft_effects::READS_OTHER_TIMES`] and the look sets a mode of [`STATEFUL_MODES`]).
pub fn needs_playback(look: &Look) -> bool {
    needs_playback_in(look, STATEFUL_MODES)
}

/// [`needs_playback`] over `modes`.
pub fn needs_playback_in(look: &Look, modes: &[(&str, &str, &[i64])]) -> bool {
    let Some(effect) = look.effect.as_deref().filter(|_| look.kind == LookKind::EffectLook) else { return false };
    if !effectcraft_effects::READS_OTHER_TIMES.contains(&effect) {
        return false;
    }
    modes
        .iter()
        .filter(|(e, _, _)| *e == effect)
        .any(|(_, param, values)| look.params().iter().any(|p| p.path == *param && matches!(&p.value, KV::Enum(i) if values.contains(&i64::from(*i)))))
}

// ---------------------------------------------------------------- caption themes ()

/// Tag of a caption-theme export file (`captions.exportThemes`): `{tag: 1, themes: [{name, tags?,
/// theme}]}`.
pub const THEMES_TAG: &str = "effectcraftCaptionThemes";

/// Whether `t` is a theme the renderer can draw: a font, sane sizes, a gradient with stops.
pub fn validate_theme(t: &CaptionTheme) -> std::result::Result<(), String> {
    let x = &t.text;
    if x.font.trim().is_empty() {
        return Err("text.font is empty".into());
    }
    if !(0.002..=1.0).contains(&x.size) {
        return Err(format!("text.size {} is outside 0.002-1 (a fraction of the comp height)", x.size));
    }
    if !(0.0..=0.2).contains(&t.stroke.width) {
        return Err(format!("stroke.width {} is outside 0-0.2 (a fraction of the comp height)", t.stroke.width));
    }
    if !(0.0..=100.0).contains(&t.shadow.opacity) || !(0.0..=5.0).contains(&t.shadow.distance) || !(0.0..=5.0).contains(&t.shadow.softness) {
        return Err("shadow: opacity 0-100, distance and softness 0-5 (fractions of the font size)".into());
    }
    if let Fill::Gradient { stops, .. } = &t.fill
        && (stops.is_empty() || stops.iter().any(|(p, _)| !(0.0..=1.0).contains(p)))
    {
        return Err("fill.gradient needs stops at positions 0-1".into());
    }
    // The page transition's length.
    if t.animation.transition.frames > 60 {
        return Err("animation.transition.frames is outside 0-60".into());
    }
    // The background box (and the emphasis one).
    for bg in std::iter::once(&t.background).chain(t.emphasis.background.as_ref()) {
        if !(0.0..=100.0).contains(&bg.opacity)
            || !(0.0..=2.0).contains(&bg.padding)
            || !(0.0..=2.0).contains(&bg.radius)
            || bg.offset.iter().any(|v| !(-5.0..=5.0).contains(v))
        {
            return Err("background: opacity 0-100, padding and radius 0-2, offset -5-5 (fractions of the font size)".into());
        }
    }
    Ok(())
}

/// A caption-theme look: the theme's JSON (without the fields that belong to a track copy:
/// `name`, `libraryId`, `modified`) as its payload.
pub fn theme_look(id: &str, name: &str, tags: Vec<String>, t: &CaptionTheme) -> std::result::Result<Look, String> {
    let mut v = serde_json::to_value(t).map_err(|e| format!("caption theme: {e}"))?;
    if let Some(o) = v.as_object_mut() {
        for k in ["name", "libraryId", "modified"] {
            o.remove(k);
        }
    }
    Ok(Look {
        id: id.to_string(),
        kind: LookKind::CaptionTheme,
        name: name.to_string(),
        tags,
        effect: None,
        version: 1,
        payload: json!({"theme": v}),
        source: Source::User,
    })
}
