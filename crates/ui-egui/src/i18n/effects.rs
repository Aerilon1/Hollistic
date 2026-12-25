//! Effect names as the interface draws them. Hollistic's interface is English only, so these
//! return the registry's own names; the panels keep calling them so drawing stays in one place.

/// The effect's name to draw: the registry's `english`.
pub(crate) fn name(_id: &str, english: &str) -> String {
    english.to_string()
}

/// The name to draw for an effect group the property tree stores as `stored` (the user may have
/// renamed it): `stored` as it is.
pub(crate) fn group(_id: &str, stored: &str) -> String {
    stored.to_string()
}

/// The label to draw for the effect category `source`.
pub(crate) fn category(source: &str) -> String {
    source.to_string()
}

/// Does the effect named `english` match the Effects & Presets search `query` (lowercase)?
pub(crate) fn matches(_id: &str, english: &str, query: &str) -> bool {
    english.to_lowercase().contains(query)
}
