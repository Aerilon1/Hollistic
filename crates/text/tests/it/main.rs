//! The crate's shared integration-test binary (each module is a former `tests/<name>.rs`).
//! `system_font_menu` is separate: it asserts that no system font scan has run in its process.

mod color_glyphs;
mod script_fallback;
mod vertical_punctuation;
