# Filmora 9 / 10 project format (the older `.wfp` layout)

`crates/filmora/src/old.rs` reads this layout; `crates/filmora/src/parse.rs` reads the Filmora 13+
JSON one. Both fill the same model (`crates/filmora/src/lib.rs`), so the import itself
(`crates/engine/src/cmd/filmora.rs`) does not depend on the layout.

Everything here was learned by reading project files saved by Filmora (clean room: no Wondershare
code or third-party converter was looked at). The survey covered 78 real projects of this layout,
saved by Filmora 9.3, 9.5 and 10.0 (engine versions reported as `(5, 9, 0, 53)`,
`(6, 0, 0, 25)` and `(6.0.0.26.X75)`). There is no reference render for this layout: what is
marked *unverified* below follows from the structure only.

## Container

A `.wfp` is a ZIP archive. This layout has no `ProjectFolder/`; instead:

| Entry | What it holds |
|---|---|
| `WSVEFolder/Project/project.xml` | The sequence: the file this reader reads |
| `WSVEFolder/project_info.json` | `document_name`, `document_framerate` (integer), `document_size` `{width, height}`, `document_duration` (frames), create / save versions |
| `WSVEFolder/Project/tracks_info.json` | `video_tracks[]` / `audio_tracks[]`: `key_track_level`, `key_track_visibled`, `key_track_locked`, track volume |
| `WSVEFolder/Medias/Config.json` | The media bin's folders (not read) |
| `WSVEFolder/Medias/{guid}/timeline.xml` | One per bin item, in the same XML form (not read: each clip carries its own media information) |
| `*.fsthumb` | Thumbnails (not read) |

The XML is UTF-8 without a declaration in every sample; the reader also accepts a byte order mark
(UTF-8 or UTF-16).

## The property tree

The whole file is one generic structure:

```xml
<TimeLine>                          <!-- the sequence -->
  <Properties Count="62">
    <Property key="Project.Video.FrameRate" type="NLERational" value="[30000000, 1000000]: 30.0000000 "/>
    <Property key="EffectBasinProp" type="CNLEPtr&lt;IUnknown&gt;" value="Interface:0000000000000000">
      <Properties Count="87"> … nested properties … </Properties>
    </Property>
  </Properties>
  <TimeLine> … one item on the sequence … </TimeLine>
  <TimeLine> … </TimeLine>
</TimeLine>
```

A property's `value` is a string whose form follows its `type`:

| `type` | Example `value` | Meaning |
|---|---|---|
| `int`, `double`, `long long`, `unsigned int` | `255`, `0.500000` | A number |
| `std::wstring` | text, or JSON | Text; some hold a JSON document (`Timeline.SpeedMarker`, `KeyFrame…Segment_0`) or an XML document (`Text.Section.CaptionData`) |
| `NLERational` | `[2529, 5]: 505.8000000 ` | A fraction (numerator, denominator), then its decimal value |
| `NLERange` | `Start:4, End:797` | An inclusive range of frame numbers |
| `NLEPoint`, `NLEPointF` | `x:1920, y:1080` | A pair |
| `NLERect`, `NLERectF` | `left:0.1, top:0.2, width:0.5, height:0.6` | A rectangle |
| `NLEColorF` | | A colour (only in screen-recorder settings) |
| `GUID` | `{…}` | An id |
| `CNLEPtr<IUnknown>` | `Interface:0000000000000000` | A nested `<Properties>` list follows inside |

Nested lists go up to three levels deep (`MediaInfo` → `kSource.Stream_0` → …). The reader flattens
each item's properties into `outer/inner` keys (`MediaInfo/kSource.Stream_0/kVideo_Width`).

## The sequence (root `TimeLine`)

| Key | Use |
|---|---|
| `Project.Video.FrameRate` (rational) | Sequence rate. Every sample used a whole rate: 24, 25, 30, 50 or 60 |
| `Project.Video.Resolution` (`x:…, y:…`) | Frame size |
| `Project.Audio.Samplerate` | Audio rate (44100 in every sample) |
| `Render.ContentRange` | `Start:0, End:n`: the sequence is `n + 1` frames long (matched the clips' end in all 78 samples) |
| `Children.Count` | Number of child items |
| `Mixer.Level.N` | Track mixer settings, as a string `level:… mute:… volume:… balance:…` (not read) |

## Items (child `TimeLine`s)

`TimelineType` says what an item is:

| `TimelineType` | What | How often (78 projects) |
|---|---|---|
| 4 | A media clip (video, audio or image) | 3145 |
| 16 | A title (holds `TimelineType` 8 text items, see below) | 419 |
| 2 | An effect clip over the tracks below it (`z.FilterName`, `z.FilterID`, `fp0…fp5`) | 87 |

`Level` places an item: 0, 1, 2… are video tracks from the bottom (0 = the main track), 1000,
1001… audio tracks. `base.Enable` 0 switches an item off (22 items).

### Time

All times are frame numbers at the item's `Render.Framerate` (always the sequence rate in the
samples):

- `Render.Position`: the frame the item starts at on the sequence.
- `Render.RangeFrameNumber` `Start:a, End:b`: the source frames used, **inclusive** (the item is
  `b - a + 1` frames long). For a speed-changed clip these are "render" frames (see Speed).
- `Render.ContentRange`: the whole source.

Two schema variants exist. Filmora 9.3 items add a `z.Marker` list (`trimStart`, `trimEnd`,
`contentEnd`, `framerate` as rationals); Filmora 9.5 and 10 items add `time.position.start`,
`time.position.end` and `time.trim.start` (rationals, in seconds). Both carry the `Render.*` frame
numbers, which the reader uses; across the samples the `time.*` values agree with them within half
a frame. Neighbouring clips on a track touch (2345 cuts) or, rarely, overlap by one frame (97, from
rounding); the reader trims such a one-frame overlap.

### Media (`MediaInfo` list on each media clip)

| Key | Use |
|---|---|
| `Absolute.FilePath` | The file, forward slashes (`C:/…`); a few are relative (Filmora's own media) |
| `Source_FileType` | 1 video, 2 audio, 3 image |
| `kMedia.Info.MediaLength` | Length in seconds (video and audio) |
| `kSource.StreamCount`, `kSource.Stream_N` | Streams; `kStream_Type` 2 video, 3 audio (others: screen-recorder data) |
| `kSource.Stream_0/kVideo_Width`, `kVideo_Height`, `kVideo_FrameRate` | Picture size and rate (images keep them at the list's top level) |
| `kAudio_Disable` | 1: the clip's sound is off |

### A video file's sound

A video file's clip on a video track plays its own sound; there is no separate audio clip unless the
user detached it, which moves the sound to an audio-track clip of the same file and marks the
picture with `UserData/Mark_TimelineDetach` 1. The reader gives such a sound-carrying picture a
sound clip of the same timing on an extra audio track per video track; the import joins the two
back into one clip with both bars. Counts: 1199 video clips with their own sound, 41 detached
pictures, 439 detached sound clips, 42 with sound off. *Unverified:* that a picture marked
`Mark_TimelineDetach` is silent (a few unmarked pictures share an audio clip's
`Key_AncestralGuid`, the id of the clip they were split from).

### Speed (`Timeline.SpeedMarker`, JSON)

```json
{"fr.num":30,"fr.den":1,"source.len":28.5,"trim.sr.start":0.133,"trim.sr.end":26.6,
 "nodes":[{"rr.start":0,"rr.end":854,"sr.start":0,"sr.end":854,"speed.num":1,"speed.den":1,
           "freeze":0,"reverse":0,"time":0,"len":28.5, …}]}
```

Each node maps the render frames `rr.start ..= rr.end` onto source frames from `sr.start` at
`speed.num / speed.den` (frames at `fr`), or, with `freeze` 1, holds frame `sr.start`. The source
frame of render frame `r` is `sr.start + (r - rr.start) × speed`. `trim.sr.start` / `trim.sr.end`
are the clip's source range in seconds (they agree with the mapping for single-node clips). Counts:
2419 single-node clips (143 at a speed other than 1, from 0.5 to 100), 45 clips with several nodes
(freeze frames: 106 freeze nodes), 129 reverse nodes. `UserData/Speed.Scale` (a rational) is 1 in
every sample.

The reader maps both ends of the clip's render range through the nodes; a clip whose nodes differ
(freeze frames, speed segments) plays at one even speed and is reported. *Unverified:* reverse
playback. `reverse` nodes keep forward source numbers (two reversed clips of one file starting
together end at the same source time), so the range is read as forward and played backwards.

### Picture

| Key | Mapped to |
|---|---|
| `Composition.Opacity` | 0–255 → opacity (8 items not 255) |
| `Composition.Mode` | Blend mode: 0 everywhere but one item; other values are reported |
| `Transform.CenterPoint` | Centre in the frame, 0–1 (0.5, 0.5 = centred), y down (416 moved) |
| `Transform.ResizeScale` | Scale, 1 = fit (420 scaled) |
| `Transform.Angle` | Rotation in degrees (63 rotated) |
| `EffectBasinProp/Mirror.Enable`, `FlipUp.Enable` | Horizontal / vertical flip (34, 4) |
| `Crop.Enabled`, `Crop.Region` | Crop, as fractions of the source (438 on) |

*Unverified:* the y direction of `CenterPoint` (y down, as in Filmora 13+'s `Position_y`, fits
titles placed near the bottom having y ≈ 0.85), that `ResizeScale` 1 means "fit" as in Filmora 13+,
and the sign of `Transform.Angle` (read as clockwise).

Reported, not carried over: `UserData/key_media_crop_start_render_rectangle` ≠ `…_end_…`
(pan and zoom, 409 photos: Filmora 9 animated photos this way by default), `KeyFrame…Segment_0`
JSON with `nodes` (none in the samples), `Animation.StringParam` (in / out animations),
`EffectBasinProp/ChromaKey.Enabled` (49), `ColorAdjust.*` values off their defaults (colour panel),
`MatchColor.Enabled`, `Render.FishEyeEnable`, `Shadow.Enabled`, object tracking,
`Stabilization.Enabled`, effects dropped on a clip (`EffectCoverProp/FilterIdxN/z.FilterName`), and
effect clips (`TimelineType` 2).

### Sound

| Key | Mapped to |
|---|---|
| `Volume.Volume` | Clip volume, read as dB (-100 = silent; 446 clips at -100) |
| `Volume.Mute` | Mute |
| `fade.aud.in.enabled` / `.range`, `fade.aud.out.*` | Fades: frames at `fade.aud.renderframerate`, when enabled and the range is above 0 |

Reported: `Volume.Balance`, `Volume.Pitch`, `Denoise.Enabled`, `AudioDucking.Enabled`,
`Mix2Mono.Enabled`, equaliser bands off 0. *Unverified:* that `Volume.Volume` is in dB (its values,
such as 8.14, 12 and -17.9, fit a dB slider).

### Transitions

An item stores the transition at its start as `xfer.left.*` and at its end as `xfer.right.*`:
`range` (frames), `timerng` (seconds, rational), `video.xfer.id` (a preset path such as
`DefaultPackage/2_Dissolve/Data/filter.xml`) and `audio.xfer.id` (always empty). Unlike Filmora 13+
(each clip stores its half), **both clips at a cut store the whole transition**: the 145 cuts with a
transition on both sides have the same length on both but one. The clips do not overlap; the
transition comes from their spare footage. A transition at a free end (155) fades from or to what
is below. Presets: Dissolve (248 sides) → cross dissolve; Fade (166) → dip to black; everything else
(Warp Zoom, Evaporate, Flash, Morph, wipes…) → cross dissolve, reported.

### Titles (`TimelineType` 16)

A title item holds two `TimelineType` 8 items: `Level` 1 (a shape, empty in every sample) and
`Level` 2 (the text). Each has `Text.Section.CaptionData`, an XML document:

```xml
<NLETitleArray><NLETitleItem><ShapeParam …/><TextNode><TextParam>
  <TextData Align="0" …>
    <CharData Title="00480069" LineSpace="0" RowSpace="0">
      <Border Enable="0" Size="4" Color1="0" Alpha="255"/>
      <Face Enable="1" Color1="16777215" Alpha="255"/>
      <Font FontName="…" Size="80" Bold="0" Italic="0"/>
      <Shadow Enable="1" …/>
    </CharData>
  </TextData>
  <Gradient Enable="0" …/>
</TextParam><EffectParam VZoom="1" HZoom="1"/><AnimationParam Type="0">
  <AnimationConfig …/>   <!-- when animated -->
</AnimationParam></TextNode></NLETitleItem></NLETitleArray>
```

- `CharData/@Title` is the text as UTF-16 code units, four hex digits each (`00480069` = "Hi").
  Several `CharData` are runs of one text with their own style (3 of 437 titles); the reader joins
  them and uses the first run's style.
- `Font/@Size` is in the text box's own units. `Text.Section.CaptionOutputSize` (`x, y`) is the box
  in the same units (about 1.27 × the size per line). The box is placed like a picture: fitted into
  the frame, then scaled by the text item's `Transform.ResizeScale` (and the title item's).
  So the text is drawn at `Size × ResizeScale × min(frame width / box width, frame height / box
  height)` pixels. For titles left at their default box this gives 2.35 to 2.45 × `Size` on a 1080p
  frame, close to the 2.2 measured on a Filmora 16 render: consistent, but *unverified* for this
  layout.
- `Transform.CenterPoint` of the text item is the box's centre in the frame (the title item's own
  transform, centred and 1 in every sample, is applied on top).
- `Face/@Color1` is read as `0xRRGGBB` (as Filmora 13+'s colours). *Unverified:* it might be
  `0xBBGGRR`; the samples' non-grey colours (`0xFFF700`, `0xFFC52F`) read as yellow and orange
  this way.
- `TextData/@Align`: 0 (775), 1 (1), 2 (62), read as left, centre, right. *Unverified.*
- `Border` → outline when enabled with a size; `Shadow` (387 on), `Gradient`, `AnimationConfig`
  (166) and the item's `Animation.StringParam` are reported.

## Hostile input

- At most `MAX_ENTRY_BYTES` (64 MB) is unpacked from any entry, whatever its header says; an
  archive listing more than 100,000 entries is refused.
- XML is parsed with `roxmltree` with document type declarations refused (so no entity, internal
  or external, can be defined: no "billion laughs", no file reads) and at most 1,000,000 nodes
  (a title's caption: 50,000 nodes, 1 MB).
- The reader walks a fixed depth (items, then three levels of property lists), reads at most
  20,000 properties per item, ignores keys over 256 bytes and values over 4 MB, and caps title text
  at 10,000 characters and speed nodes at 10,000.
- Every number is checked: rates must be between 0.5 and 1000 fps, times are clamped to a week,
  track levels past 256 are reported and left out, and non-finite values are ignored.
