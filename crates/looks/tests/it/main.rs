//! The looks store's pure tests (moved from the engine's `tests_looks`; the command
//! tests and the built-in preset data's tests stay in `effectcraft-engine`'s `it`).

mod apply;
mod store;
// Looks made before the Neural Model list shrank keep their model.
mod flow_models;
// AI Restore / AI Upscale looks made before their Model lists lost rows.
mod ai_models;
