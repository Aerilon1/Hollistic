# Audio mixer and buses: what to know

The audio buses (`audio.bus.*`) and the Audio panel's Mixer page (Window ▸ Audio). The commands are in
`crates/engine/src/cmd/audio_bus.rs`, the mixdown in `crates/render/src/audio_bus.rs`, the
panels in `crates/ui-egui/src/panels/{audio_mixer,audio_bus_ui}.rs`.

## Switches and inert buses

- A bus layer is always heard: its Audio and Solo switches do nothing in the mixdown (its
  Effects switch bypasses its effects).
- The first bus of a key in stack order is the live one; a duplicate (paste, `edit.duplicate`
  puts the copy above, so the copy goes live and the original goes inert) is skipped. The Edit
  header (on the FX button) and the mixer strip mark a track or master bus that has inert
  duplicates; `audio.bus.removeInert` ("Remove inert buses") deletes every bus layer the mixdown
  ignores, in one undo step. `audio.bus.list` reports `inert` with the reason.
- A comp converted back from a sequence keeps its track buses inert (their tracks are gone);
  `sequence.convert {on: false}` says so in its `note`.

## How the meters read

- Track taps in a bus plan are measured before the master chain: a Limiter on the master shows
  its gain reduction on the Master meter only, never on the track meters.
- Scrub audio and nested precomps aren't tapped: the meters are dark while scrubbing and for
  sound that comes from inside a precomp.
- An effect that only works on layers (`layers_only_on_buses`) passes through on a bus.

## Effect parameters

An audio rack effect may declare grouped parameters (`group/param` ids): the mixdown reads the
sub-groups of the effect group and passes them to the effect keyed by the full path.

## Output

WAV and AIFF exports are the audio itself: Audio Output (Auto / On / Off) does not apply to
them, they always write their sound, and Loudness normalises them. The Render Queue menu does not
offer those rows for them.
