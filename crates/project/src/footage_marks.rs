//! In / Out marks saved on a footage item ([`crate::Footage::marks`]): the range of
//! the source that adding the item to a composition or a sequence uses (the layer keeps the whole
//! source; only its In / Out change). Set in the Footage panel (`footage.setIn` / `setOut`).

use serde::{Deserialize, Serialize};

/// A range of source frames, both ends inclusive, at the footage's frame rate (so it survives
/// Interpret Footage ▸ Conform to frame rate: the same frames stay marked).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceRange {
    pub in_frame: i64,
    pub out_frame: i64,
    /// The item was made by Make Subclip (the Project panel's
    /// Type says Subclip); saved only when set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub subclip: bool,
}

/// The saved marks of a footage item (`None`: the whole source).
///
/// They are not part of the footage's pixels: `Debug` prints nothing of them, so the render and
/// disk caches and the analyses keyed by the footage's interpretation (Warp Stabilizer, 3D Camera
/// Tracker) stay valid while the marks change. Equality (undo, "modified") does see them.
#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Marks(pub Option<SourceRange>);

impl std::fmt::Debug for Marks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Marks")
    }
}

/// Markers the user logs on a footage item ([`crate::Footage::user_markers`]), at
/// footage (source) time, sorted by time. They are kept apart from [`crate::Footage::markers`]
/// (the file's own cue points, which Reload Footage replaces with the probed list), so a reload
/// keeps them. Like [`Marks`] they are no part of the footage's pixels: `Debug` prints nothing of
/// them, so the caches keyed by the footage stay valid while the log changes; equality (undo,
/// "modified") sees them.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UserMarkers(pub Vec<crate::Marker>);

impl std::fmt::Debug for UserMarkers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UserMarkers")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_markers_debug_hides_the_list_and_json_is_the_bare_list() {
        let m = UserMarkers(vec![crate::Marker { comment: "a".into(), ..Default::default() }]);
        assert_eq!(format!("{m:?}"), format!("{:?}", UserMarkers::default()));
        assert!(serde_json::to_string(&m).unwrap().starts_with("[{"));
        assert_eq!(serde_json::from_str::<UserMarkers>("[]").unwrap(), UserMarkers::default());
    }

    #[test]
    fn marks_debug_hides_the_range_and_json_is_the_bare_range() {
        let m = Marks(Some(SourceRange { in_frame: 3, out_frame: 9, ..Default::default() }));
        assert_eq!(format!("{m:?}"), format!("{:?}", Marks(None)));
        assert_eq!(serde_json::to_string(&m).unwrap(), r#"{"inFrame":3,"outFrame":9}"#);
        assert_eq!(serde_json::from_str::<Marks>("null").unwrap(), Marks(None));
    }
}
