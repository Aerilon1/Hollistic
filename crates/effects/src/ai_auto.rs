//! The "Auto" model choice of the AI effects.
//!
//! An AI effect whose model popup is set to Auto asks [`resolve`] which model that means on this
//! machine: the default of AI Engine ▸ Defaults when it is installed, else the first installed
//! model in a fixed preference order, else the default (the effect then reports the missing
//! model). The desktop app and the CLI install the resolver through `effectcraft-aibridge`
//! (`defaults`), which works from a snapshot of the settings and of the models on disk taken when
//! the settings are applied and when the models change: a render never reads the disk to
//! resolve, so it resolves the same way frame after frame.
//!
//! Content keys of an Auto instance take the **resolved** id, never "auto": the cache then
//! follows a changed default.

use std::sync::{Arc, OnceLock, RwLock};

/// Which family of models an Auto choice picks from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AutoKind {
    /// Upscalers (AI Upscale).
    Upscale,
    /// Frame interpolation (AI in-betweens).
    Interp,
}

impl AutoKind {
    pub const ALL: [AutoKind; 2] = [AutoKind::Upscale, AutoKind::Interp];
}

/// What Auto picked, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The model's wire name (`v3-mono-large`, `compact`, `rife4.25`).
    pub id: String,
    pub why: Why,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// The default of AI Engine ▸ Defaults, installed.
    Default,
    /// The default isn't installed: the first installed model in the preference order.
    DefaultNotInstalled { default: String },
    /// No model of the kind is installed: the default (the effect reports it missing).
    NothingInstalled,
    /// The default is installed but its estimated memory passes this machine's AI
    /// budget: the next installed model in the preference order that fits.
    TooLarge { default: String },
}

/// Resolves an Auto choice (installed by `effectcraft-aibridge`).
pub trait AutoResolver: Send + Sync {
    /// `None`: no answer for `kind` (the effect uses its spec default).
    fn resolve(&self, kind: AutoKind) -> Option<Resolved>;
}

fn slot() -> &'static RwLock<Option<Arc<dyn AutoResolver>>> {
    static SLOT: OnceLock<RwLock<Option<Arc<dyn AutoResolver>>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

/// Install (or remove, with `None`) the process-wide resolver.
pub fn set_resolver(r: Option<Arc<dyn AutoResolver>>) {
    match slot().write() {
        Ok(mut g) => *g = r,
        Err(p) => *p.into_inner() = r,
    }
}

/// What Auto means for `kind` now. `None` without a resolver (no AI runtime: the effect uses its
/// spec default).
pub fn resolve(kind: AutoKind) -> Option<Resolved> {
    let r = match slot().read() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };
    r?.resolve(kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed;

    impl AutoResolver for Fixed {
        fn resolve(&self, kind: AutoKind) -> Option<Resolved> {
            (kind == AutoKind::Upscale).then(|| Resolved { id: "compact".into(), why: Why::Default })
        }
    }

    /// Without a resolver Auto has no answer; with one it asks it, per kind; removing it goes back.
    #[test]
    fn ai_auto_resolves_through_the_installed_resolver() {
        set_resolver(None);
        assert_eq!(resolve(AutoKind::Upscale), None);
        set_resolver(Some(Arc::new(Fixed)));
        assert_eq!(resolve(AutoKind::Upscale), Some(Resolved { id: "compact".into(), why: Why::Default }));
        assert_eq!(resolve(AutoKind::Interp), None);
        set_resolver(None);
        assert_eq!(resolve(AutoKind::Upscale), None);
    }
}
