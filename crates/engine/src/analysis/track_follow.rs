//! Hollistic: Follow an Object. One choice makes a clip (a title, sticker, image or shape)
//! follow something that moves in the clip under it, as in CapCut.
//!
//! `track.follow` (in `cmd/track.rs`) builds it from the motion tracker: a one-point Transform
//! tracker on the clip below, its feature region the box drawn around the object at the playhead,
//! its attach point where the follower is now (so it doesn't jump) and the follower as its Motion
//! Target; then a forward analysis as the usual background track job (progress and Stop in the
//! Background Jobs list and the Tracker panel). When the job ends, [`Session::finish_follow`]
//! applies the track as Position keyframes on the follower and folds everything since the start
//! into one undo step, "Follow an Object". A stopped or failed analysis takes it all back. The
//! tracker stays on the clip below, so the Tracker panel can refine and re-apply it.
//!
//! An edit made while the analysis runs (an undo, another change) keeps the steps apart instead
//! of folding them: folding would throw that edit's undo step away.

use std::sync::Arc;

use effectcraft_project::{ItemId, LayerId, Project, Uid};

use crate::tracking::{Dims, TrackProgress, apply};
use crate::{EngineError, Event, History, Session};

/// The undo step a follow makes.
pub const STEP: &str = "Follow an Object";

/// A follow whose analysis runs.
pub struct FollowJob {
    pub comp: ItemId,
    /// The clip the object is in (the tracker's layer).
    pub source: LayerId,
    pub tracker: Uid,
    /// The clip that follows.
    pub follower: LayerId,
    /// The project and the history before the follow's first step.
    pub snap: Arc<Project>,
    pub history: History,
    /// The project the analysis' own undo step records (taken just before it starts).
    pub analysed: Arc<Project>,
}

impl Session {
    /// The clip being made to follow something while its analysis runs: (comp, follower).
    pub fn following(&self) -> Option<(ItemId, LayerId)> {
        self.follow.as_ref().map(|f| (f.comp, f.follower))
    }

    /// Nothing was recorded since the analysis started: its step is still the newest one.
    fn follow_untouched(&self, f: &FollowJob) -> bool {
        self.history.redo.is_empty() && self.history.undo.last().is_some_and(|(_, p)| Arc::ptr_eq(p, &f.analysed))
    }

    /// Take back the steps a follow made before its analysis could start (`snap`, `history`: as
    /// they were before its first step).
    pub(crate) fn abandon_follow(&mut self, snap: &Arc<Project>, history: History) {
        self.follow = None;
        self.rollback_undo(STEP, snap, history);
    }

    /// The track job (`comp`, `layer`, `tracker`) ended (`st`): when it was a follow's, apply it or
    /// take it back, and say so. `true`: it was a follow (the caller adds no toast of its own).
    pub(crate) fn finish_follow(&mut self, comp: ItemId, layer: LayerId, tracker: Uid, st: &TrackProgress) -> bool {
        let Some(f) = self.follow.take_if(|f| f.comp == comp && f.source == layer && f.tracker == tracker) else { return false };
        let untouched = self.follow_untouched(&f);
        let stopped = match (&st.error, st.cancelled) {
            (Some(e), _) => Some(format!("Follow an Object stopped: {e}. Nothing was changed.")),
            (None, true) => Some("Follow an Object stopped. Nothing was changed.".to_string()),
            _ if st.done == 0 => Some("Follow an Object: the object couldn't be followed. Nothing was changed.".to_string()),
            _ => None,
        };
        self.follow_failed = None;
        if let Some(message) = stopped {
            self.follow_failed = Some(message.clone());
            if untouched {
                self.rollback_undo(STEP, &f.snap, f.history);
            }
            self.events.push(Event::Toast { message, error: st.error.is_some() });
            return true;
        }
        let applied = self.edit(STEP, None, |proj, _| apply(proj, comp, layer, tracker, Dims::XY).map_err(EngineError::Other));
        match applied {
            Ok(n) => {
                if untouched {
                    self.fold_undo(STEP, &f.snap, f.history);
                }
                let lost = if st.low_confidence_stop { " (it lost the object there)" } else { "" };
                self.events.push(Event::Toast { message: format!("The clip now follows the object for {n} frames{lost}"), error: false });
            }
            Err(e) => {
                if untouched {
                    self.rollback_undo(STEP, &f.snap, f.history);
                }
                let message = format!("Follow an Object: {e}");
                self.follow_failed = Some(message.clone());
                self.events.push(Event::Toast { message, error: true });
            }
        }
        true
    }
}
