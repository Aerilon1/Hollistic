//! The pure logic of the audio commands: the meter slot, the measuring parameters,
//! Normalize's planning and the bus helpers. The command tests (through a `Session`) are in
//! `effectcraft-engine`'s `tests/it` (`tests_loudness_cmds`, `tests_audio_bus`, `tests_eq_preset`).

mod bus;
mod measure;
mod meter;
mod normalize;
