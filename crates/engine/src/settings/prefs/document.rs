use super::choices::{APPEARANCE_MODES, DARK_THEMES, LANGUAGES, LIGHT_THEMES, THEMES, WINDOW_GRAPHICS, choices, is_choice, theme_family};
use super::recent::{MAX_EFFECTS_FAVORITES, MAX_RECENT_SCRIPTS};
use super::sections::{CompPreset, default_labels, parse_hex};
use super::{Appearance, General, Hardware, Map, PREFS_VERSION, Prefs, Startup, Value, json};

/// Bring an older settings document up to [`PREFS_VERSION`].
///
/// - version 0/1 (early builds) kept a flat object: `undoLevels`, `autoSaveEnabled`,
///   `autoSaveMinutes`, `autoSaveVersions`, `labelNames` (array) and `theme` at the top level.
/// - version 2 defaulted the disk cache to 100 GB, more than most laptops have free; upstream
///   turns the stored old default into its new 20 GB. not here — the fork's
///   `disk.diskCacheMaxGb` is the total budget of every cache (the AI caches too, `cache_budget`),
///   100 GB is the fork's own default, and the stored value is kept.
/// - version 3 and earlier could still hold `createSplitLayersAbove: false`, the default before
///   #2083 (every save kept it); upstream switches it to After Effects' default, above.
///   Not here — the user's stored choice is kept (new settings still start above).
pub fn migrate(mut v: Value) -> Value {
    let Some(obj) = v.as_object_mut() else { return json!({}) };
    let version = obj.get("version").and_then(Value::as_u64).unwrap_or(0);
    if version < 2 {
        let moved = |from: &str, page: &str, key: &str, obj: &mut Map<String, Value>| {
            if let Some(x) = obj.remove(from) {
                let p = obj.entry(page.to_string()).or_insert_with(|| json!({}));
                if let Some(p) = p.as_object_mut() {
                    p.entry(key.to_string()).or_insert(x);
                }
            }
        };
        moved("undoLevels", "general", "undoLevels", obj);
        moved("autoSaveEnabled", "autoSave", "enabled", obj);
        moved("autoSaveMinutes", "autoSave", "intervalMinutes", obj);
        moved("autoSaveVersions", "autoSave", "maxVersions", obj);
        moved("theme", "appearance", "theme", obj);
        if let Some(Value::Array(names)) = obj.remove("labelNames") {
            let mut labels = default_labels();
            for (l, n) in labels.iter_mut().zip(names) {
                if let Some(n) = n.as_str() {
                    l.name = n.to_string();
                }
            }
            obj.insert("labels".into(), serde_json::to_value(labels).unwrap_or_default());
        }
    }
    // upstream's version 3 (disk cache 100 GB → 20 GB) and version 4
    // (`createSplitLayersAbove: false` → true) rewrites are left out: the user's stored disk-cache
    // budget and split-layer choice stay as they are (see above).
    // Settings saved before appearance modes had one theme: keep showing it, as a fixed Dark or
    // Light mode, instead of switching established users to Auto.
    if let Some(a) = obj.get_mut("appearance").and_then(Value::as_object_mut)
        && !a.contains_key("appearanceMode")
        && let Some(theme) = a.get("theme").and_then(Value::as_str).map(str::to_string)
        && let Some((mode, slot)) = theme_family(&theme)
    {
        a.insert("appearanceMode".into(), json!(mode));
        a.insert(slot.into(), json!(theme));
    }
    // AI Memory is retired into the hardware allowance: read once, never
    // written again. Conservative and Generous become Custom once the card is known
    // (`hardware::finish_legacy`); an allowance already saved wins.
    if let Some(old) = obj.get_mut("memory").and_then(Value::as_object_mut).and_then(|m| m.remove("aiMemory"))
        && let Some(old @ ("conservative" | "generous")) = old.as_str()
        && !obj.contains_key("hardware")
    {
        obj.insert("hardware".into(), json!({"preset": "custom", "legacyAiMemory": old}));
    }
    migrate_older(obj);
    // Hollistic: settings from before Hardware Decoding had a choice hold only the switch:
    // on means Automatic (NVIDIA first, then Windows), off stays off.
    if let Some(i) = obj.get_mut("import").and_then(Value::as_object_mut)
        && !i.contains_key("hardwareDecoder")
        && let Some(on) = i.get("hardwareDecode").and_then(Value::as_bool)
    {
        i.insert("hardwareDecoder".into(), json!(if on { "auto" } else { "off" }));
    }
    obj.insert("version".into(), json!(PREFS_VERSION));
    v
}

/// `prefs.json` is written whole, so settings saved in earlier versions hold the old
/// defaults as if chosen. Once (`previews.defaults1920` records it): Cache Frames When Idle goes on,
/// and the preview shortcuts saved at Auto, the old default, go to Adaptive; a
/// shortcut at another Resolution keeps it (Shift+Numpad 0's factory Half, or Auto chosen there).
/// An empty document is a new install: the defaults already are the new ones.
fn migrate_older(obj: &mut Map<String, Value>) {
    if obj.is_empty() || obj.get("previews").and_then(|p| p.get("defaults1920")).is_some() {
        return;
    }
    let previews = obj.entry("previews".to_string()).or_insert_with(|| json!({}));
    if let Some(p) = previews.as_object_mut() {
        p.insert("cacheFramesWhenIdle".into(), json!(true));
        p.insert("defaults1920".into(), json!(true));
    } else {
        *previews = json!({"cacheFramesWhenIdle": true, "defaults1920": true});
    }
    if let Some(sc) = obj.get_mut("preview").and_then(Value::as_object_mut) {
        for k in ["spacebar", "shiftSpacebar", "numpad0", "altNumpad0"] {
            if let Some(r) = sc.get_mut(k).and_then(Value::as_object_mut).and_then(|o| o.get_mut("resolution"))
                && r.as_str() == Some("auto")
            {
                *r = json!("adaptive");
            }
        }
    }
}

impl Prefs {
    /// Parse a settings document (migrating older layouts; unknown keys are kept, bad values
    /// fall back to defaults).
    pub fn from_json(text: &str) -> Prefs {
        let v: Value = serde_json::from_str(text).unwrap_or_else(|_| json!({}));
        let v = migrate(v);
        let mut p: Prefs = match serde_json::from_value(v.clone()) {
            Ok(p) => p,
            // One bad value shouldn't lose everything: take each page that parses.
            Err(_) => {
                let mut base = serde_json::to_value(Prefs::default()).unwrap_or_default();
                if let (Some(b), Some(o)) = (base.as_object_mut(), v.as_object()) {
                    // Only the settings' own pages are tried one by one (each trial parses the
                    // whole document): any other key is kept as it is, so a document of many
                    // unknown keys costs one pass, not one parse per key.
                    let pages: Vec<String> = b.keys().cloned().collect();
                    for (k, x) in o {
                        if !pages.contains(k) {
                            b.insert(k.clone(), x.clone());
                            continue;
                        }
                        let mut trial = b.clone();
                        trial.insert(k.clone(), x.clone());
                        if serde_json::from_value::<Prefs>(Value::Object(trial)).is_ok() {
                            b.insert(k.clone(), x.clone());
                        }
                    }
                }
                serde_json::from_value(base).unwrap_or_default()
            }
        };
        p.normalize();
        p
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Clamp values into their valid ranges and fill missing labels.
    pub fn normalize(&mut self) {
        self.version = PREFS_VERSION;
        self.editing.normalize();
        self.comp_presets.retain(CompPreset::is_valid);
        let mut seen = std::collections::HashSet::new();
        self.effects_favorites.retain(|id| !id.is_empty() && seen.insert(id.clone()));
        self.effects_favorites.truncate(MAX_EFFECTS_FAVORITES);
        if !is_choice(WINDOW_GRAPHICS, &self.startup.window_graphics) {
            self.startup.window_graphics = Startup::default().window_graphics;
        }
        let g = &mut self.general;
        if !is_choice(LANGUAGES, &g.language) {
            g.language = General::default().language;
        }
        g.undo_levels = g.undo_levels.clamp(1, 99);
        g.path_point_size = g.path_point_size.clamp(3, 20);
        g.recent_items = g.recent_items.clamp(1, 30);
        let a = &mut self.auto_save;
        a.interval_minutes = a.interval_minutes.clamp(1, 240);
        a.max_versions = a.max_versions.clamp(1, 99);
        let ap = &mut self.appearance;
        let mut seen = std::collections::BTreeSet::new();
        ap.favorite_themes.retain(|id| is_choice(THEMES, id) && seen.insert(id.clone()));
        if !is_choice(APPEARANCE_MODES, &ap.appearance_mode) {
            ap.appearance_mode = Appearance::default().appearance_mode;
        }
        if !is_choice(DARK_THEMES, &ap.dark_theme) {
            ap.dark_theme = Appearance::default().dark_theme;
        }
        if !is_choice(LIGHT_THEMES, &ap.light_theme) {
            ap.light_theme = Appearance::default().light_theme;
        }
        // The legacy single theme mirrors the theme a fixed mode shows (Auto depends on the
        // system, so it keeps the last one).
        match ap.appearance_mode.as_str() {
            "dark" => ap.theme = ap.dark_theme.clone(),
            "light" => ap.theme = ap.light_theme.clone(),
            _ if !is_choice(THEMES, &ap.theme) => ap.theme = ap.dark_theme.clone(),
            _ => {}
        }
        self.appearance.brightness = self.appearance.brightness.clamp(-1.0, 1.0);
        self.appearance.ui_scale = self.appearance.ui_scale.clamp(75, 200);
        let defaults = default_labels();
        self.labels.truncate(defaults.len());
        for d in defaults.iter().skip(self.labels.len()) {
            self.labels.push(d.clone());
        }
        for (l, d) in self.labels.iter_mut().zip(&defaults) {
            if parse_hex(&l.color).is_none() {
                l.color = d.color.clone();
            }
        }
        let m = &mut self.memory;
        m.layer_cache_mb = m.layer_cache_mb.clamp(64, 1 << 20);
        m.media_cache_mb = m.media_cache_mb.clamp(64, 1 << 20);
        m.preview_cache_mb = m.preview_cache_mb.clamp(64, 1 << 20);
        let h = &mut self.hardware;
        if !is_choice(crate::hardware::PRESETS, &h.preset) {
            h.preset = Hardware::default().preset;
        }
        h.ram_gb = if h.ram_gb.is_finite() { h.ram_gb.clamp(0.0, 1024.0) } else { 0.0 };
        h.vram_gb = if h.vram_gb.is_finite() { h.vram_gb.clamp(0.0, 256.0) } else { 0.0 };
        h.gpu_percent = h.gpu_percent.clamp(10, 100);
        h.cpu_percent = h.cpu_percent.clamp(10, 100);
        // Hollistic: the choice decides; the old switch follows it.
        let im = &mut self.import;
        if !is_choice(super::choices::HARDWARE_DECODERS, &im.hardware_decoder) {
            im.hardware_decoder = (if im.hardware_decode { "auto" } else { "off" }).into();
        }
        im.hardware_decode = im.hardware_decoder != "off";
        self.grids.grid_spacing = self.grids.grid_spacing.clamp(1.0, 10_000.0);
        let n = self.general.recent_items as usize;
        self.recent_projects.truncate(n);
        self.recent_scripts.truncate(MAX_RECENT_SCRIPTS);
    }

    /// The value at a dotted key (`general.undoLevels`, `labels.3.color`); `""` = everything.
    pub fn get(&self, key: &str) -> Option<Value> {
        let v = serde_json::to_value(self).ok()?;
        if key.is_empty() {
            return Some(v);
        }
        let ptr = format!("/{}", key.replace('.', "/"));
        v.pointer(&ptr).cloned()
    }

    /// Set the value at a dotted key. The key must exist and the value must have its type.
    pub fn set(&mut self, key: &str, value: Value) -> Result<(), String> {
        if let Some(c) = choices(key)
            && !value.as_str().is_some_and(|v| is_choice(c, v))
        {
            let all: Vec<&str> = c.iter().map(|(_, v)| *v).collect();
            return Err(format!("`{key}` expects one of {}", all.join(", ")));
        }
        // Hollistic: a number outside the Settings dialog's range is refused, not quietly stored as
        // the nearest end (Levels of Undo 200 became 99 with no word).
        if let Some(n) = value.as_f64()
            && let Some((lo, hi)) = number_range(key)
            && !(lo..=hi).contains(&n)
        {
            return Err(format!("`{key}` must be from {lo} to {hi}"));
        }
        let favorites = if key == "appearance.favoriteThemes" {
            Some(&value)
        } else if key == "appearance" {
            value.get("favoriteThemes")
        } else {
            None
        };
        if let Some(favorites) = favorites {
            let values = favorites.as_array().ok_or("favorite themes must be a list")?;
            let mut seen = std::collections::BTreeSet::new();
            for value in values {
                let id = value.as_str().ok_or("favorite theme must be a string")?;
                if !is_choice(THEMES, id) || !seen.insert(id) {
                    return Err("unknown or duplicate favorite theme".into());
                }
            }
        }
        // Older clients set the single theme (by key, or inside the page object): it still picks
        // a visible theme, fixing the mode to its family.
        let legacy_theme = key == "appearance.theme" || (key == "appearance" && value.get("theme").is_some() && value.get("appearanceMode").is_none());
        let mut v = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        let ptr = format!("/{}", key.replace('.', "/"));
        let slot = v.pointer_mut(&ptr).ok_or_else(|| format!("unknown setting `{key}`"))?;
        let value = coerce(slot, value).ok_or_else(|| format!("`{key}` expects a {}", kind_name(slot)))?;
        *slot = value;
        let mut next: Prefs = serde_json::from_value(v).map_err(|e| format!("`{key}`: {e}"))?;
        let (a, b) = (&self.appearance, &next.appearance);
        let only_theme_changed = a.theme != b.theme && a.appearance_mode == b.appearance_mode && a.dark_theme == b.dark_theme && a.light_theme == b.light_theme;
        if legacy_theme || only_theme_changed {
            next.appearance.select_theme();
        }
        // Hollistic: the old switch set alone (older clients): off is Off, on is Automatic.
        let (a, b) = (&self.import, &mut next.import);
        if a.hardware_decode != b.hardware_decode && a.hardware_decoder == b.hardware_decoder {
            b.hardware_decoder = (if b.hardware_decode { "auto" } else { "off" }).into();
        }
        next.normalize();
        *self = next;
        Ok(())
    }

    /// Reset one page (`general`, `labels`, `autoSave`…) or everything (`None`). Open Recent and
    /// the saved composition presets are kept.
    pub fn reset(&mut self, page: Option<&str>) -> Result<(), String> {
        let d = Prefs::default();
        let Some(page) = page else {
            *self = Prefs {
                recent_projects: std::mem::take(&mut self.recent_projects),
                recent_footage: std::mem::take(&mut self.recent_footage),
                recent_presets: std::mem::take(&mut self.recent_presets),
                recent_scripts: std::mem::take(&mut self.recent_scripts),
                recent_fonts: std::mem::take(&mut self.recent_fonts),
                effects_favorites: std::mem::take(&mut self.effects_favorites),
                preview: std::mem::take(&mut self.preview),
                comp_presets: std::mem::take(&mut self.comp_presets),
                ..d
            };
            return Ok(());
        };
        let keys: Vec<&str> = match page {
            "project" => vec!["project", "autoSave"],
            "memory" => vec!["memory", "hardware"],
            p => vec![section_key(p).ok_or_else(|| format!("unknown settings page `{p}`"))?],
        };
        let dv = serde_json::to_value(&d).map_err(|e| e.to_string())?;
        for k in keys {
            if let Some(x) = dv.get(k) {
                self.set(k, x.clone())?;
            }
        }
        Ok(())
    }
}

/// Settings key of a page id (`3d` → `threeD`).
pub fn section_key(page: &str) -> Option<&'static str> {
    Some(match page {
        "general" => "general",
        "startup" => "startup",
        "project" => "project",
        "autoSave" | "autosave" => "autoSave",
        "composition" | "display" => "composition",
        "editing" => "editing",
        "previews" => "previews",
        "appearance" => "appearance",
        "grids" => "grids",
        "labels" => "labels",
        "type" => "type",
        "import" => "import",
        "export" => "export",
        "audio" => "audio",
        "disk" => "disk",
        "memory" => "memory",
        "video" => "video",
        "3d" | "threeD" => "threeD",
        "scripting" => "scripting",
        "roto" => "roto",
        "face" => "face",
        _ => return None,
    })
}

/// Settings page id for a page name, including older After Effects page names
/// (Auto-Save → Project, Media & Disk Cache → Disk, Memory & Performance → Memory & CPU…).
pub fn page_id(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase().replace([' ', '&', '-', '_'], "");
    let id = match n.as_str() {
        "general" => "general",
        "startup" | "startuprepair" => "startup",
        "project" | "autosave" | "newproject" => "project",
        "editing" | "sequence" | "sequences" => "editing",
        "previews" | "preview" => "previews",
        "appearance" => "appearance",
        "grids" | "gridsguides" => "grids",
        "type" => "type",
        "import" => "import",
        "export" | "output" => "export",
        "audio" | "audiohardware" | "audiooutputmapping" => "audio",
        "disk" | "mediadiskcache" | "mediacache" => "disk",
        "memory" | "memorycpu" | "memoryperformance" => "memory",
        "3d" | "threed" => "3d",
        "scripting" | "scriptingexpressions" | "expressions" => "scripting",
        // Hollistic: Composition, Labels, Video, Roto Brush and Face Tracking
        // are no longer pages; their settings stay (`prefs.get` / `prefs.set` / `prefs.reset`).
        _ => return None,
    };
    Some(id)
}

fn kind_name(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "list",
        Value::Object(_) => "object",
        Value::Null => "value",
    }
}

/// `value` converted to the type of `slot` (numbers from strings, booleans from 0/1…).
fn coerce(slot: &Value, value: Value) -> Option<Value> {
    Some(match (slot, value) {
        (Value::Bool(_), Value::Bool(b)) => json!(b),
        (Value::Bool(_), Value::Number(n)) => json!(n.as_f64()? != 0.0),
        (Value::Bool(_), Value::String(s)) => json!(matches!(s.as_str(), "true" | "on" | "1" | "yes")),
        (Value::Number(cur), v) => {
            let f = match &v {
                Value::Number(n) => n.as_f64()?,
                Value::String(s) => s.trim().parse().ok()?,
                _ => return None,
            };
            if cur.is_u64() || cur.is_i64() { json!(f.round().max(0.0) as u64) } else { json!(f) }
        }
        (Value::String(_), Value::String(s)) => json!(s),
        (Value::String(_), Value::Number(n)) => json!(n.to_string()),
        (Value::Array(_), v @ Value::Array(_)) => v,
        (Value::Object(_), v @ Value::Object(_)) => v,
        _ => return None,
    })
}

/// Hollistic: the range the Settings dialog gives (or gave, for a setting taken off it) the number
/// setting `key` (`None` for any other).
fn number_range(key: &str) -> Option<(f64, f64)> {
    super::dialog::pages().into_iter().flat_map(|p| p.items).chain(super::dialog::RETIRED.iter().copied()).find_map(|item| match item {
        super::dialog::Item::Setting { key: k, kind: super::dialog::Kind::Int(lo, hi, _), .. } if k == key => Some((lo as f64, hi as f64)),
        super::dialog::Item::Setting { key: k, kind: super::dialog::Kind::Float(lo, hi, _), .. } if k == key => Some((lo, hi)),
        _ => None,
    })
}
