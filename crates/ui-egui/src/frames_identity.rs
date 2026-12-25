//! The per-revision identity work of [`super::Frames::identity`] and
//! [`super::frame_migrate::kept_frames`] without whole-project copies and repeated walks.
//!
//! On a two-hour Single-word caption track (about 10 000 caption layers) the UI frame after an
//! edit of one caption took about 1.1 s, and every Resolution change about 0.3 s: comparing the
//! two versions of the comp cloned the whole comp three times (the layers' names put back, the
//! markers put back, the layers cleared), about 150 ms each; and the "could anything read
//! markers / names" walks over every layer's properties ran seven times per edit.
//!
//! - [`comps_same_pixels`] compares a comp's own fields on copies without layers ([`shell`]) and
//!   the layers one by one, copying only a layer that differs (as `frame_migrate::same_layer`).
//! - [`ProjectFlags`] is those walks done once per project version (one walk for all flags),
//!   remembered for the last few versions.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Weak};

use effectcraft_engine::project::{Comp, ItemKind, Node, Project, PropGroup};

/// Whether `a` and `b` draw the same pixels: [`super::same_pixels`] with the layers' names,
/// labels and comments ignored unless `names_count` (the rule of `same_pixels_but_names`), and
/// markers ignored unless `markers_count`. Copies only the comps' own fields and the layers that
/// differ.
pub(super) fn comps_same_pixels(a: &Comp, b: &Comp, markers_count: bool, names_count: bool) -> bool {
    a.layers.len() == b.layers.len()
        && super::same_pixels(&shell(a), &shell(b), markers_count)
        && a.layers.iter().zip(&b.layers).all(|(x, y)| super::frame_migrate::same_layer(x, y, markers_count, names_count))
}

/// `c` without its layers, for comparing its own fields ([`Comp::same_pixels`] on two shells).
/// Every field is named (no `..`): a new field must be copied here. `edit` and `captions` are
/// left out: `same_pixels` ignores them (the test `a_shell_compares_like_the_whole_comp` checks),
/// and a two-hour transcript's captions are large.
pub(super) fn shell(c: &Comp) -> Comp {
    let Comp {
        width,
        height,
        pixel_aspect,
        frame_rate,
        duration,
        display_start,
        background,
        work_area,
        layers: _,
        markers,
        shutter_angle,
        shutter_phase,
        motion_blur_samples,
        motion_blur_adaptive_limit,
        renderer,
        hide_shy,
        enable_motion_blur,
        enable_frame_blending,
        draft_3d,
        preserve_frame_rate,
        preserve_resolution,
        poster_time,
        global_light,
        guides,
        essential,
        edit: _,
        captions: _,
        ai,
        resolution,
    } = c;
    Comp {
        width: *width,
        height: *height,
        pixel_aspect: *pixel_aspect,
        frame_rate: *frame_rate,
        duration: *duration,
        display_start: *display_start,
        background: *background,
        work_area: *work_area,
        layers: Default::default(),
        markers: markers.clone(),
        shutter_angle: *shutter_angle,
        shutter_phase: *shutter_phase,
        motion_blur_samples: *motion_blur_samples,
        motion_blur_adaptive_limit: *motion_blur_adaptive_limit,
        renderer: *renderer,
        hide_shy: *hide_shy,
        enable_motion_blur: *enable_motion_blur,
        enable_frame_blending: *enable_frame_blending,
        draft_3d: *draft_3d,
        preserve_frame_rate: *preserve_frame_rate,
        preserve_resolution: *preserve_resolution,
        poster_time: *poster_time,
        global_light: global_light.clone(),
        guides: guides.clone(),
        essential: essential.clone(),
        edit: None,
        captions: None,
        ai: ai.clone(),
        resolution: *resolution,
    }
}

/// What in a project lets more of its state change pixels, found in one walk over every layer's
/// properties. Room for more rules (Flow Retime markers): add a field and its test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectFlags {
    /// A layer has an expression (expressions can read anything: markers, names, other times).
    pub expressions: bool,
    /// A layer with an enabled Flow Retime has markers (its `cut` / `hold` markers force the
    /// drawings' events, 1365). here, so `kept_frames` counts them too.
    pub flow_markers: bool,
    /// A layer has AI Protect set (it reads another layer).
    pub ai_protect: bool,
    /// An enabled Flicker or Jolt fires on the comp's markers (Trigger ▸ Sequence
    /// Markers, or a keyed / expression Trigger: `on_beat::reads_markers`).
    pub beat_markers: bool,
    /// An audio visualiser hears its comp's sound (Audio Source ▸ Sequence Mix /
    /// All Audio Layers): it reads that sound around its frames, past the edited layer's span.
    pub mix_heard: bool,
}

thread_local! {
    /// How many walks this thread made ([`ProjectFlags::of`]); tests count their own thread's.
    static WALKS: Cell<usize> = const { Cell::new(0) };
    /// The last projects this thread walked (the identities are taken on the UI thread), by
    /// address. A `Weak` keeps the allocation, so no other project can take the address while its
    /// entry is here, and `Arc::make_mut` moves a project with a `Weak` to a new allocation
    /// instead of changing it in place: an entry whose `Weak` still upgrades to the same `Arc`
    /// describes that project as it is.
    static KNOWN: RefCell<Vec<(Weak<Project>, ProjectFlags)>> = const { RefCell::new(Vec::new()) };
}

const KNOWN_MAX: usize = 8;

impl ProjectFlags {
    /// The flags of `project`: the expressions walk (`project_has_expressions`) and one walk for
    /// the effects.
    pub fn of(project: &Project) -> ProjectFlags {
        WALKS.with(|w| w.set(w.get() + 1));
        fn walk(g: &PropGroup, f: &mut ProjectFlags) {
            f.beat_markers |= effectcraft_engine::effects::on_beat::reads_markers(g);
            for c in &g.children {
                if let Node::Group(sub) = c {
                    walk(sub, f);
                }
            }
        }
        let mut f = ProjectFlags {
            expressions: super::project_has_expressions(project),
            flow_markers: super::project_has_flow_markers(project),
            ..ProjectFlags::default()
        };
        for i in project.items.values() {
            if let ItemKind::Comp(c) = &i.kind {
                for l in &c.layers {
                    walk(&l.props, &mut f);
                    f.ai_protect |= l.switches.ai_protect.is_some();
                    f.mix_heard |= effectcraft_engine::project::mix_heard::hears_comp(l);
                }
            }
        }
        f
    }

    /// The project uses something upstream's dirty spans
    /// ([`effectcraft_engine::project::Project::dirty_spans`]) can't see: markers or names read by
    /// the fork's effects, or AI Protect's layer reference. Its frames then move by the fork's
    /// [`super::frame_migrate::kept_frames`] instead.
    pub fn fork_rules(self) -> bool {
        self.flow_markers || self.ai_protect || self.beat_markers || self.mix_heard
    }

    /// [`Self::of`] once per version of `project` (the last [`KNOWN_MAX`] are remembered).
    pub fn cached(project: &Arc<Project>) -> ProjectFlags {
        let same = |w: &Weak<Project>| w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, project));
        if let Some(f) = KNOWN.with_borrow(|k| k.iter().find(|(w, _)| same(w)).map(|(_, f)| *f)) {
            return f;
        }
        let f = ProjectFlags::of(project);
        KNOWN.with_borrow_mut(|k| {
            k.retain(|(w, _)| w.strong_count() > 0);
            if k.len() >= KNOWN_MAX {
                k.remove(0);
            }
            k.push((Arc::downgrade(project), f));
        });
        f
    }

    /// The walks this thread has made so far (for tests).
    pub fn walks() -> usize {
        WALKS.with(Cell::get)
    }
}

#[cfg(test)]
#[path = "frames_identity_tests.rs"]
mod tests;
