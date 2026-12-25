//! Plain-language help for the keyboard shortcut editor: a category for every bindable action
//! (in words people new to video editing know) and a one- or two-sentence explanation of what
//! it does and when to use it.
//!
//! [`DESCRIPTIONS`] holds hand-written text keyed by command id or binding key
//! (`clip.trimToTime {"edge":"in"}`); [`TEMPLATES`] covers whole families of entries that differ
//! only by a parameter (every Window ▸ panel, every blending mode); anything else gets a
//! sentence built from its label and menu path ([`explain`]). Nothing here ever shows a command
//! id or JSON to people.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value;

use super::{Bindable, binding_key, normalize};

/// The categories of the editor's left column, in order.
pub const CATEGORIES: &[&str] = &[
    "Playback",
    "Timeline editing",
    "Clips",
    "Tools",
    "Keyframes & animation",
    "Effects",
    "Audio",
    "Captions & AI",
    "View & panels",
    "File",
    "Project",
    "Settings & help",
    "Advanced / layers",
];

/// Commands another lane adds; their descriptions stay in the table and the "no unknown ids"
/// test tolerates them until they land.
pub const PENDING_IDS: &[&str] = &[];

/// Category of one action, from its command id (and a few exceptions by id).
pub fn category(b: &Bindable) -> &'static str {
    category_of(&b.command)
}

/// Category of a command id.
pub fn category_of(id: &str) -> &'static str {
    match id {
        "app.quit" | "templates.saveAs" => return "File",
        "app.commandPalette" | "app.keyboardShortcuts" => return "Settings & help",
        "app.newComp" | "app.compSettings" | "app.solidSettings" | "app.projectSetup" => return "Project",
        "app.home" => return "View & panels",
        "timeline.editTool" => return "Tools",
        "edit.removeSilenceDialog"
        | "edit.removeFillersDialog"
        | "edit.autoClipDialog"
        | "edit.cutToSpeakerDialog"
        | "edit.analyzeSilence"
        | "edit.autoClipPreview" => {
            return "Captions & AI";
        }
        "layer.autoReframe" | "layer.sceneEditDetection" | "layer.autoFaceBlur" | "layer.aiProtect" | "comp.upscale" => {
            return "Captions & AI";
        }
        "footage.go" | "footage.step" | "footage.panelPlay" | "footage.panelShuttle" | "footage.panelGoToIn" | "footage.panelGoToOut" => {
            return "Playback";
        }
        "comp.addMarker" | "layer.addMarker" => return "Timeline editing",
        _ => {}
    }
    if id.starts_with("layer.style.") {
        return "Effects";
    }
    if id.starts_with("timeline.keyAt.") || id.starts_with("layer.applyTextPreset") || id.starts_with("layer.addTextAnimator") {
        return "Keyframes & animation";
    }
    if id.starts_with("timeline.zoom") || id.starts_with("timeline.scroll") {
        return "View & panels";
    }
    if id.starts_with("timeline.reveal") {
        return "Advanced / layers";
    }
    let prefix = id.split(['.', ' ', ':']).next().unwrap_or_default();
    match prefix {
        "playback" | "time" | "shuttle" => "Playback",
        "edit" | "sequence" | "tracks" | "timeline" | "markers" | "cuts" => "Timeline editing",
        "clip" | "footage" => "Clips",
        "tool" => "Tools",
        "keys" | "anim" | "curves" => "Keyframes & animation",
        "effect" | "effects" | "looks" | "color" | "lut" => "Effects",
        "audio" => "Audio",
        "captions" | "ai" | "detect" | "cutout" | "cache" | "transcript" => "Captions & AI",
        "view" | "viewer" | "window" | "ui" => "View & panels",
        "file" | "templates" | "renderQueue" | "render" | "essential" => "File",
        "project" | "comp" => "Project",
        "app" | "help" | "prefs" | "shortcuts" => "Settings & help",
        _ => "Advanced / layers",
    }
}

/// Hand-written explanations, keyed by command id or binding key (`command {params}`).
pub const DESCRIPTIONS: &[(&str, &str)] = &[
    // ---- Playback and moving around
    ("playback.toggle", "Starts or stops playing your video from the playhead. The quickest way to watch what you have made so far."),
    ("playback.stop", "Stops playback and leaves the playhead where it is."),
    (
        "playback.ramPreview",
        "Plays a smooth preview using the Preview panel's settings for the 0 key on the number pad. Frames are prepared first, so it plays at full speed.",
    ),
    (
        "playback.preview.shiftSpacebar",
        "Plays a preview with the Preview panel's second set of settings (the ones for Shift+Space). Useful for a quick, lower-quality look.",
    ),
    ("playback.preview.shiftNumpad0", "Plays a preview with the Preview panel's settings for Shift and the 0 key on the number pad."),
    ("playback.preview.altNumpad0", "Plays a preview with the Preview panel's settings for Alt and the 0 key on the number pad."),
    ("playback.audio", "Turns sound on or off while previewing. Switch it off when you only care about the picture."),
    ("playback.cacheWhenIdle", "Lets the editor prepare frames in the background while you are not doing anything, so playback is smoother later."),
    ("playback.scrubAudio", "Plays a tiny bit of sound at the playhead, so you can hear where you are while dragging through the timeline."),
    ("playback.shuttle {\"direction\":\"reverse\"}", "Plays backwards; press again to rewind faster. Great for finding a spot by ear and eye."),
    ("playback.shuttle {\"direction\":\"stop\"}", "Stops shuttle playback (the J / K / L style playback controls)."),
    ("playback.shuttle {\"direction\":\"forward\"}", "Plays forwards; press again to play faster. Great for skimming through long footage."),
    ("time.nextFrame", "Moves the playhead one frame later. Use it to find the exact frame for a cut."),
    ("time.previousFrame", "Moves the playhead one frame earlier. Use it to find the exact frame for a cut."),
    ("time.forward10", "Moves the playhead ten frames later."),
    ("time.back10", "Moves the playhead ten frames earlier."),
    ("time.arrow.next", "Moves the playhead one frame later with the right arrow key."),
    ("time.arrow.previous", "Moves the playhead one frame earlier with the left arrow key."),
    ("time.arrow.forward10", "Moves the playhead ten frames later."),
    ("time.arrow.back10", "Moves the playhead ten frames earlier."),
    ("time.start", "Jumps the playhead to the very beginning of your video."),
    ("time.end", "Jumps the playhead to the very end of your video."),
    ("time.nextEdit", "Jumps the playhead to the next cut between clips. Handy for checking each edit in turn."),
    ("time.previousEdit", "Jumps the playhead back to the previous cut between clips."),
    ("time.nextMarker", "Jumps the playhead to the next marker you placed."),
    ("time.previousMarker", "Jumps the playhead back to the previous marker you placed."),
    ("time.nextKey", "Jumps the playhead to the next keyframe or marker of the selected layers."),
    ("time.previousKey", "Jumps the playhead back to the previous keyframe or marker of the selected layers."),
    ("time.nextInOut", "Jumps to where the next layer starts or ends."),
    ("time.previousInOut", "Jumps back to where the previous layer starts or ends."),
    ("time.layerIn", "Jumps to the first frame of the selected layer or clip."),
    ("time.layerOut", "Jumps to the last frame of the selected layer or clip."),
    ("time.workAreaStart", "Jumps to the start of the range (the part of the timeline that previews and exports)."),
    ("time.workAreaEnd", "Jumps to the end of the range (the part of the timeline that previews and exports)."),
    ("time.set", "Opens a box where you type an exact time to jump to."),
    ("footage.go {\"to\":\"in\"}", "In the trim window, jumps to the In point you set."),
    ("footage.go {\"to\":\"out\"}", "In the trim window, jumps to the Out point you set."),
    ("footage.go {\"to\":\"start\"}", "In the trim window, jumps to the first frame of the footage."),
    ("footage.go {\"to\":\"end\"}", "In the trim window, jumps to the last frame of the footage."),
    ("footage.step {\"frames\":1}", "In the trim window, moves one frame later."),
    ("footage.step {\"frames\":-1}", "In the trim window, moves one frame earlier."),
    ("footage.panelPlay", "Plays or pauses the footage in the trim window."),
    ("footage.panelShuttle", "Shuttles through the footage in the trim window, faster with each press."),
    ("footage.panelGoToIn", "In the trim window, jumps to the In point."),
    ("footage.panelGoToOut", "In the trim window, jumps to the Out point."),
    // ---- Timeline editing
    ("edit.undo", "Takes back your last change. Press it again to go further back."),
    ("edit.redo", "Brings back a change you just undid."),
    ("edit.cut", "Removes the selection and keeps a copy, so you can paste it somewhere else."),
    ("edit.copy", "Copies the selection so you can paste it somewhere else."),
    ("edit.paste", "Puts what you copied or cut at the playhead or into the selected layer."),
    ("edit.clear", "Deletes the selection without keeping a copy."),
    ("edit.duplicate", "Makes a copy of the selected items right next to the originals."),
    ("edit.selectAll", "Selects everything in the panel you are working in."),
    ("edit.deselectAll", "Clears the selection, so nothing is selected."),
    ("edit.splitLayer", "Cuts the selected layer in two at the playhead, so each part can be moved or changed on its own."),
    ("edit.liftWorkArea", "Removes the range part of the selected clips and leaves an empty gap."),
    ("edit.extractWorkArea", "Removes the range part of the selected clips and closes the gap, so later material moves earlier."),
    ("edit.history", "Shows the list of your recent changes, so you can jump back to an earlier state."),
    ("edit.copyExpressionOnly", "Copies only the expression of the selected property, not its value or keyframes."),
    ("edit.copyWithPropertyLinks", "Copies layers so their pasted copies stay linked to the originals' settings."),
    ("edit.pasteReversedKeyframes", "Pastes copied keyframes in reverse order, so an animation plays backwards."),
    ("edit.selectLabelGroup", "Selects every item with the same label colour as the selected one."),
    ("edit.purgeUndo", "Forgets the undo history to free memory. You can't undo earlier changes afterwards."),
    ("edit.editOriginal", "Opens the selected footage in the program it was made with."),
    ("comp.addMarker", "Puts a marker at the playhead. Markers are little flags that help you find important moments later."),
    ("layer.addMarker", "Puts a marker on the selected layer at the playhead, for example on a beat or a word."),
    ("markers.delete", "Removes the selected marker."),
    ("markers.dialog", "Opens the settings of the selected marker: its name, colour and length."),
    ("sequence.new", "Starts a new video timeline (a sequence) where you arrange clips one after another."),
    ("sequence.fromFootage", "Makes a new timeline that matches the selected media's size and frame rate, with the media already on it."),
    ("sequence.toggleRipple", "Turns ripple editing on or off. With ripple on, deleting or trimming a clip moves later clips along so no gap is left."),
    ("sequence.settings {\"ripple\":\"off\"}", "Turns ripple editing off: removing a clip leaves a gap."),
    ("sequence.settings {\"ripple\":\"track\"}", "Ripple only the track you edit: later clips on that track close up the gap."),
    ("sequence.settings {\"ripple\":\"all\"}", "Ripple every track: later clips on all tracks move together so everything stays in sync."),
    ("sequence.toggleAutoCrossfade", "Turns automatic short fades between overlapping audio clips on or off, to avoid clicks."),
    ("sequence.tidy", "Packs clips onto as few tracks as possible and removes empty tracks."),
    ("sequence.trimToContent", "Makes the timeline end where the last clip ends."),
    ("sequence.convert", "Turns a composition into a sequence, so you can edit it as clips on tracks."),
    ("sequence.setMaster", "Makes this timeline the main one that opens first and exports by default."),
    ("tracks.add", "Adds a new empty video track to the timeline."),
    ("tracks.add {\"audio\":true}", "Adds a new empty audio track to the timeline."),
    ("tracks.delete", "Removes the selected track and the clips on it."),
    (
        "tracks.selectAll {\"all\":true,\"from\":\"playhead\"}",
        "Selects every clip that starts after the playhead, so you can move the rest of the edit at once.",
    ),
    ("timeline.zoomIn", "Zooms into the timeline to see more detail around the playhead."),
    ("timeline.zoomOut", "Zooms out of the timeline to see more of your video at once."),
    ("timeline.zoomFit", "Zooms the timeline so the whole video fits in the panel."),
    ("timeline.zoomToSelection", "Zooms the timeline so the selected clips fill the panel."),
    ("timeline.zoomFrameToggle", "Switches between zooming in to single frames and seeing the whole video."),
    ("timeline.scrollToTime", "Scrolls the timeline so you can see the playhead."),
    ("timeline.scrollToLayer", "Scrolls the timeline so the selected layer is at the top."),
    ("timeline.workAreaBegin", "Starts the range at the playhead. Only the range is previewed and exported."),
    ("timeline.workAreaEnd", "Ends the range at the playhead. Only the range is previewed and exported."),
    ("timeline.moveInToTime", "Moves the selected layer so it starts at the playhead."),
    ("timeline.moveOutToTime", "Moves the selected layer so it ends at the playhead."),
    ("timeline.trimInToTime", "Cuts off the start of the selected layer up to the playhead."),
    ("timeline.trimOutToTime", "Cuts off the end of the selected layer from the playhead on."),
    ("timeline.graphEditor", "Opens Curves: the graph of how values change over time, to fine-tune animation speed."),
    ("timeline.editSpeedCurve", "Opens the speed graph of the selected clip, to speed it up or slow it down smoothly."),
    // ---- Clips
    ("clip.split", "Cuts the clip under the playhead into two clips. The basic move for removing a part or rearranging."),
    ("clip.trimToTime {\"edge\":\"in\"}", "Cuts off the start of the clip up to the playhead."),
    ("clip.trimToTime {\"edge\":\"out\"}", "Cuts off the end of the clip from the playhead on."),
    ("clip.rippleTrimIn", "Cuts off the start of the clip up to the playhead and moves the rest of the edit earlier so no gap is left."),
    ("clip.rippleTrimOut", "Cuts off the end of the clip from the playhead and moves later clips earlier so no gap is left."),
    ("clip.rippleDelete", "Deletes the selected clips and closes the gap they leave, so the rest of the edit moves up."),
    ("clip.delete", "Deletes the selected clips, with the clips linked to them, and leaves a gap where they were."),
    ("clip.closeGaps", "Removes every empty space between clips, so they play back to back."),
    ("clip.closeGap", "Removes the empty space at the playhead by moving later clips earlier."),
    ("clip.fillGap", "Fills the empty space at the playhead by stretching the clip before it."),
    ("clip.cut", "Removes the selected clips and keeps a copy to paste elsewhere."),
    ("clip.copy", "Copies the selected clips so you can paste them somewhere else."),
    ("clip.paste", "Pastes copied clips at the playhead, on top of what is there."),
    ("clip.pasteInsert", "Pastes copied clips at the playhead and pushes later clips along to make room."),
    ("clip.duplicate", "Makes a copy of the selected clips right after them."),
    ("clip.replace", "Swaps the selected clip for the item selected in the Project panel, keeping its place and length."),
    ("clip.detachAudio", "Separates a clip's sound from its picture, so you can move or delete them on their own."),
    ("clip.relink", "Joins a clip's sound and picture back together after they were separated."),
    ("clip.toggleLink", "Links or unlinks the picture and sound of a clip, so they move together or separately."),
    ("clip.group", "Groups the selected clips so they move and get selected together."),
    ("clip.ungroup", "Splits a group of clips back into separate clips."),
    ("clip.enable {\"audio\":true}", "Mutes or unmutes the sound of the selected clips."),
    ("clip.enable {\"audio\":false}", "Hides or shows the picture of the selected clips."),
    ("clip.fade {\"edge\":\"in\",\"length\":1}", "Adds a one-second fade at the start of the clip, from black and silence."),
    ("clip.fade {\"edge\":\"out\",\"length\":1}", "Adds a one-second fade at the end of the clip, to black and silence."),
    ("clip.transition {\"kind\":\"dissolve\"}", "Adds a soft cross-dissolve between this clip and the next one."),
    ("clip.transition {\"remove\":true}", "Removes the transition on the selected cut."),
    ("anim.applyInOut", "Puts an In or Out animation (fade, slide, zoom, pop, wipe...) on the start or end of the selected clips."),
    ("anim.inOutPresets", "Lists the In and Out animation presets for clips."),
    ("clip.nudge {\"frames\":-1}", "Moves the selected clips one frame earlier."),
    ("clip.nudge {\"frames\":1}", "Moves the selected clips one frame later."),
    ("clip.nudge {\"frames\":-10}", "Moves the selected clips ten frames earlier."),
    ("clip.nudge {\"frames\":10}", "Moves the selected clips ten frames later."),
    ("clip.gain {\"delta\":1}", "Makes the selected clips a little louder (one decibel)."),
    ("clip.gain {\"delta\":-1}", "Makes the selected clips a little quieter (one decibel)."),
    ("clip.markClip", "Sets the range to the selected clip, so you can preview or export just that part."),
    ("clip.addTitle", "Puts a text title on the timeline at the playhead."),
    ("clip.addAdjustment", "Adds an adjustment layer at the playhead: effects you put on it change every track below it."),
    ("clip.addCredits", "Adds rolling credits to the end of your video."),
    ("clip.freezeFrame", "Holds the frame under the playhead as a still picture."),
    ("clip.reverse", "Plays the selected clip backwards."),
    ("clip.enableTimeRemap", "Lets you change the clip's speed over time with keyframes."),
    ("clip.precompose", "Puts the selected clip inside its own timeline, so you can treat it as one piece."),
    ("clip.stretch", "Changes the clip's speed by stretching or squeezing it to a new length."),
    ("clip.slip", "Changes which part of the source the clip shows, without moving or resizing it."),
    ("clip.slide", "Moves a clip between its neighbours, which get longer or shorter to fit."),
    ("clip.roll", "Moves a cut point between two clips, making one longer and the other shorter."),
    ("footage.open", "Opens the selected footage in the trim window, to choose the part you want before using it."),
    ("footage.setIn", "Marks where the part you want begins (the In point)."),
    ("footage.setOut", "Marks where the part you want ends (the Out point)."),
    ("footage.clearInOut", "Removes the In and Out points, so the whole footage is used."),
    ("footage.panelClearInOut", "Removes the In and Out points in the trim window."),
    ("footage.makeSubclip", "Saves the part between In and Out as a new item in your project."),
    ("footage.overlayEdit", "Puts the marked part of the footage on the timeline at the playhead, over what is there."),
    ("footage.rippleInsertEdit", "Inserts the marked part of the footage at the playhead, pushing later clips out of the way to make room."),
    ("clip.matchFrame", "Opens the source of the clip under the playhead in the trim window at the exact frame shown."),
    ("footage.removeDeadFrames", "Finds and hides repeated or broken frames in the footage."),
    // ---- Tools
    ("tool.selection", "Picks the Selection tool: click to select things and drag to move them. The tool you use most."),
    ("tool.hand", "Picks the Hand tool: drag to move your view around without changing anything."),
    ("tool.zoom", "Picks the Zoom tool: click to zoom in on the picture, Alt-click to zoom out."),
    ("tool.rotate", "Picks the Rotation tool: drag a layer to turn it."),
    ("tool.panBehind", "Picks the Pan Behind tool: moves a layer's pivot point (the point it turns and scales around)."),
    ("tool.shape", "Picks the shape tools: draw rectangles, ellipses, stars and more. Press again to switch between them."),
    ("tool.pen", "Picks the Pen tool: click points to draw your own shapes and masks."),
    ("tool.type", "Picks the Type tool: click in the picture to add text."),
    ("tool.brush", "Picks the painting tools: paint, clone or erase on a layer."),
    ("tool.camera", "Picks the camera tools to look around a 3D scene. Press again to switch between them."),
    ("tool.orbit", "Picks the Orbit tool: drag to circle the 3D camera around your scene."),
    ("tool.panCamera", "Picks the Pan Camera tool: drag to slide the 3D camera sideways."),
    ("tool.dolly", "Picks the Dolly tool: drag to move the 3D camera closer or further away."),
    ("tool.rotoBrush", "Picks the Remove Background tool: paint over a person or object to cut it out from the background."),
    ("tool.autoCutout", "Picks the Remove Background tool: paint over a person or object to cut it out from the background."),
    ("timeline.editTool {\"tool\":\"razor\"}", "Picks the Razor tool: click a clip to cut it in two at that spot."),
    ("timeline.editTool {\"tool\":\"select\"}", "Picks the Selection tool in the timeline: click clips to select them and drag to move them."),
    ("timeline.editTool {\"tool\":\"roll\"}", "Picks the Rolling Edit tool: drag a cut to move it, one clip gets longer and the other shorter."),
    (
        "timeline.editTool {\"tool\":\"trackForward\"}",
        "Picks the Track Select Forward tool: click or drag a clip to select it and every clip after it (hold Shift for only its own track).",
    ),
    // ---- Keyframes and animation
    (
        "anim.addKeyframe",
        "Adds a keyframe for the selected property at the playhead. Keyframes record a value at a moment, so things can move or change over time.",
    ),
    ("keys.easyEase", "Makes the selected keyframes start and stop smoothly instead of abruptly."),
    ("keys.curve", "Shapes the change after, before or on both sides of the selected keyframes: Linear, Smooth, Slow, Fast, Overshoot or Hold."),
    ("keys.easyEaseIn", "Makes motion slow down smoothly as it reaches the selected keyframes."),
    ("keys.easyEaseOut", "Makes motion speed up smoothly as it leaves the selected keyframes."),
    ("keys.toggleHold", "Makes the selected keyframes jump to the next value instead of moving smoothly."),
    ("keys.copy", "Copies the selected keyframes."),
    ("keys.paste", "Pastes copied keyframes at the playhead."),
    ("keys.delete", "Deletes the selected keyframes."),
    ("keys.deselectAll", "Clears the selection of keyframes and properties."),
    ("keys.nudgeForward", "Moves the selected keyframes one frame later."),
    ("keys.nudgeBackward", "Moves the selected keyframes one frame earlier."),
    ("keys.nudgeForward10", "Moves the selected keyframes ten frames later."),
    ("keys.nudgeBackward10", "Moves the selected keyframes ten frames earlier."),
    ("keys.selectEqual", "Selects every keyframe with the same value as the selected one."),
    ("keys.timeReverse", "Reverses the order of the selected keyframes, so the animation plays backwards."),
    ("keys.interpolation", "Opens the settings for how motion moves between the selected keyframes."),
    ("keys.velocity", "Opens the settings for how fast motion enters and leaves the selected keyframes."),
    ("keys.easePreset", "Applies a ready-made easing curve to the selected keyframes."),
    ("keys.audioToKeyframes", "Turns the loudness of your audio into keyframes, so things can move to the beat."),
    ("keys.setMuted", "Turns the selected keyframes off without deleting them."),
    ("anim.applyPreset", "Applies a saved animation preset to the selected layers."),
    ("anim.savePreset", "Saves the selected effects and animation as a preset you can use again."),
    ("anim.browsePresets", "Opens the list of animation presets so you can pick one."),
    ("anim.reveal {\"kind\":\"keyframes\"}", "Opens up the properties of the selected layers that have keyframes, so you can find the animation."),
    ("anim.reveal {\"kind\":\"modified\"}", "Opens up every property you changed on the selected layers."),
    ("timeline.keyAt.position", "Adds or removes a Position keyframe on the selected layers at the playhead."),
    ("timeline.keyAt.scale", "Adds or removes a Scale keyframe on the selected layers at the playhead."),
    ("timeline.keyAt.rotation", "Adds or removes a Rotation keyframe on the selected layers at the playhead."),
    ("timeline.keyAt.opacity", "Adds or removes an Opacity keyframe on the selected layers at the playhead."),
    ("timeline.keyAt.anchor", "Adds or removes an Anchor Point keyframe on the selected layers at the playhead."),
    ("prop.setExpression", "Adds an expression (a small formula) to the selected property, to drive it automatically."),
    ("prop.separateDimensions", "Splits a position into separate X and Y values, so each can be animated on its own."),
    ("layer.applyTextPreset {\"preset\":\"typewriter\"}", "Makes the selected text appear letter by letter, like it is being typed."),
    // ---- Effects
    ("effect.removeAll", "Removes every effect from the selected layers."),
    ("effect.manage", "Opens the list of effects, where you can turn effects on or off and see what is installed."),
    ("layer.style.dropShadow", "Adds a shadow behind the selected layer."),
    ("layer.style.outerGlow", "Adds a soft glow around the selected layer."),
    ("layer.style.stroke", "Adds an outline around the selected layer."),
    ("layer.style.removeAll", "Removes every layer style (shadow, glow, outline…) from the selected layer."),
    ("layer.style.colorOverlay", "Covers the selected layer with a single colour."),
    // ---- Audio
    ("audio.normalize", "Makes the selected clips evenly loud, so no part is much louder or quieter than the rest."),
    ("audio.isolateVoice", "Cleans up speech by turning down background noise and music."),
    (
        "audio.cleanUpVoiceDialog",
        "Makes a voice recording sound finished: YouTube loudness, less background noise, shorter pauses and a clearer voice, in one step.",
    ),
    ("audio.recordVoiceOver", "Records your voice from a microphone and puts it on the timeline at the playhead, ready to clean up."),
    ("record.screen", "Records your whole screen or one window, with your microphone and the computer's sound, and puts it on the timeline at the playhead."),
    ("record.webcam", "Records your webcam with your microphone and puts it on the timeline at the playhead."),
    ("audio.detectBeats", "Finds the beats in the music and marks them, so you can cut to the rhythm."),
    ("audio.duck", "Turns the music down automatically whenever someone speaks."),
    ("audio.analyzeLoudness", "Measures how loud your video is, so you can match the level platforms expect."),
    ("audio.bus.select", "Opens the sound effects of the selected track, like EQ or compression."),
    ("audio.bus.select {\"master\":true}", "Opens the sound effects that apply to the whole mix."),
    ("audio.resetLoudness", "Clears the loudness meter, to start a fresh measurement."),
    // ---- Captions and AI
    ("captions.generate", "Listens to the speech in your video and writes captions for it automatically."),
    ("captions.exportDialog", "Saves your captions as a subtitle file, for YouTube or other players."),
    ("captions.importDialog", "Loads captions from a subtitle file."),
    ("captions.split", "Splits the selected caption in two at the playhead."),
    ("captions.merge", "Joins the selected captions into one."),
    ("captions.addTrack", "Adds a new caption track, for example for a second language."),
    ("captions.clear", "Removes all captions."),
    ("captions.transcript", "Shows the text of everything said in the video, so you can edit by text."),
    ("edit.removeSilenceDialog", "Finds pauses with no sound and offers to cut them out, to tighten talking videos."),
    ("edit.removeFillersDialog", "Finds filler words like \"um\" and \"uh\" and offers to cut them out."),
    ("edit.autoClipDialog", "Finds the best moments of a long video and turns them into short clips."),
    ("edit.cutToSpeakerDialog", "Switches the picture automatically to whoever is talking, for interviews and podcasts."),
    ("layer.autoReframe", "Keeps the main subject in frame when you change the video's shape, for example to vertical."),
    ("layer.autoReframe {\"scope\":\"all\"}", "Keeps the main subject in frame on every clip after you change the video's shape."),
    ("layer.sceneEditDetection", "Finds the cuts inside a long clip and splits it into separate shots."),
    ("layer.autoFaceBlur", "Finds faces in the selected clip and blurs them automatically, to protect people's privacy."),
    ("captions.dubToEnglish", "Adds an English voice that speaks the translated lines of your clips, each at its own time."),
    ("captions.readAloud", "Speaks your captions or titles with an English voice, so you get a voice-over without recording one."),
    ("captions.dubVoice.download", "Gets the English voice that Dub to English and Read Text Aloud speak with. You only need it once."),
    ("detect.run", "Finds objects such as people, cars or animals in the selected clip."),
    ("cutout.toLayer", "Puts the cut-out person or object on its own new layer."),
    ("comp.upscale", "Makes the whole video sharper at a larger size (up to 4K) using AI."),
    // ---- View and panels
    ("view.zoomIn", "Makes the picture in the viewer bigger, to see details."),
    ("view.zoomOut", "Makes the picture in the viewer smaller, to see all of it."),
    ("view.fit", "Fits the whole picture into the viewer."),
    ("view.actualSize", "Shows the picture at its real size (100%), pixel for pixel."),
    ("view.fitUpTo100", "Fits the picture into the viewer, but never larger than its real size."),
    ("view.fullScreen", "Fills the whole screen with the editor."),
    ("view.rulers", "Shows or hides rulers along the edges of the viewer."),
    ("view.guides", "Shows or hides the guide lines you dragged out of the rulers."),
    ("view.grid", "Shows or hides a grid over the picture, to line things up."),
    ("view.snapToGrid", "Makes things you drag jump to the grid lines."),
    ("view.snapToGuides", "Makes things you drag jump to the guide lines."),
    ("view.lockGuides", "Locks the guide lines so you don't move them by accident."),
    ("view.clearGuides", "Removes all guide lines."),
    ("view.safeMargins", "Shows the safe margins: keep titles inside them so no TV or phone cuts them off."),
    ("view.transparencyGrid", "Shows see-through parts of the picture as a checkerboard instead of black."),
    ("view.layerControls", "Shows or hides the handles and outlines drawn on selected layers."),
    ("view.playbackStats", "Shows how fast playback really runs, to spot slow parts."),
    ("view.snapping", "Turns snapping on or off: things you drag jump to edges, the playhead and markers."),
    ("view.newViewer", "Opens a second viewer, to watch two things side by side."),
    ("view.nextItem", "Shows the next timeline in the viewer."),
    ("view.previousItem", "Shows the previous timeline in the viewer."),
    ("view.res.full", "Shows the preview at full quality. Slower, but sharpest."),
    ("view.res.half", "Shows the preview at half quality, for smoother playback on slower computers."),
    ("view.res.quarter", "Shows the preview at quarter quality, for the fastest playback."),
    ("view.theme.toggle", "Switches to the next colour theme of the editor (dark, darker, light)."),
    ("view.theme.dark", "Switches the editor to the dark theme."),
    ("view.theme.light", "Switches the editor to the light theme."),
    ("view.reset3DView", "Puts the 3D view back to where it started."),
    ("window.maximizePanel", "Makes the panel under the mouse fill the window; press again to go back."),
    ("window.maximizeApp", "Makes the editor window fill the screen, or brings it back to its old size."),
    ("window.toggleCompTimeline", "Moves the keyboard focus between the viewer and the timeline."),
    ("window.nextPanel", "Shows the next panel in the same group of tabs."),
    ("window.previousPanel", "Shows the previous panel in the same group of tabs."),
    ("window.closePanel", "Closes the panel you are working in."),
    ("window.closeAll", "Closes the panel you are working in, or all viewers."),
    ("window.resetWorkspace", "Puts all panels back where this workspace keeps them."),
    ("window.saveWorkspace", "Remembers the current arrangement of panels in this workspace."),
    ("window.saveWorkspaceAs", "Saves the current arrangement of panels as a new workspace."),
    ("app.home", "Goes back to the start screen, where you open or create projects."),
    // ---- File
    ("file.newProject", "Starts a new, empty project."),
    ("file.open", "Opens a project you saved before."),
    ("file.save", "Saves your project. Do this often."),
    ("file.saveAs", "Saves your project under a new name or in a new place."),
    ("file.saveCopy", "Saves a copy of your project and keeps working on the original."),
    ("file.incrementAndSave", "Saves a numbered new version of your project (v2, v3…), so older versions stay safe."),
    ("file.revert", "Throws away the changes since you last saved and goes back to the saved project."),
    ("file.close", "Closes the panel item you are working on."),
    ("file.closeProject", "Closes the project. You are asked to save first if needed."),
    ("file.import", "Brings video, audio, pictures or other files into your project."),
    ("file.importMultiple", "Brings several files into your project, one after another."),
    ("file.importAndTrim", "Brings a video into your project and lets you choose the part you want first."),
    ("file.importFilmora", "Opens a Filmora project and brings its timeline into Hollistic."),
    ("file.importProject", "Brings another Hollistic project into this one."),
    ("file.importSolid", "Adds a plain coloured picture to your project."),
    ("file.reloadFootage", "Reads the selected media again, after you changed the file in another program."),
    ("file.replaceFootage", "Swaps the selected media for another file everywhere it is used."),
    ("file.relinkFootage", "Finds media that moved or was renamed, so missing clips show again."),
    ("file.collectFiles", "Copies the project and every file it uses into one folder, to hand it to someone else."),
    ("file.removeUnusedFootage", "Removes media from the project that is not used anywhere."),
    ("file.revealInFinder", "Shows the selected file in your computer's file browser."),
    ("file.projectSettings", "Opens the project's settings, such as how time is shown and colour settings."),
    ("file.openRecent", "Opens the project you worked on most recently."),
    ("file.runScript", "Runs a script file that automates a task."),
    ("file.openDemoProject", "Opens a small example project to explore."),
    ("app.quit", "Closes the editor. You are asked to save first if needed."),
    ("renderQueue.add", "Adds this video to the export list, so you can save it as a video file."),
    ("renderQueue.pause", "Pauses or continues a running export between frames without losing what has already been encoded."),
    ("file.export", "Opens the Export window to save your video as a file you can share."),
    ("render.preRender", "Saves a slow-to-play part as a finished video, so it plays smoothly from then on."),
    ("render.saveCurrentPreview", "Saves the preview you just watched as a video file."),
    ("comp.saveFrameAs", "Saves the frame under the playhead as a picture file."),
    ("comp.copyFrame", "Copies the frame under the playhead as a picture, to paste into another program."),
    ("templates.saveAs", "Saves your project as a template, to start new projects from it."),
    // ---- Project
    ("comp.new", "Creates a new timeline: a canvas where you stack and animate clips."),
    ("comp.settings", "Opens the settings of the active timeline: its size, frame rate and length."),
    ("comp.trimToWorkArea", "Shortens the timeline to the range."),
    ("comp.cropToRegionOfInterest", "Crops the timeline to the area you marked in the viewer."),
    ("comp.makeVersions", "Makes vertical, square and portrait copies of your video that stay linked to the original."),
    ("comp.setPosterTime", "Uses the frame at the playhead as the thumbnail of this timeline."),
    ("project.newFolder", "Adds a folder to the Project panel, to keep your files tidy."),
    ("project.duplicate", "Makes a copy of the selected items in the Project panel."),
    ("project.rename", "Renames the selected item in the Project panel."),
    ("project.deleteWithoutConfirmation", "Deletes the selected project items straight away, without asking first."),
    ("sequence.makeVersion {\"aspect\":\"9:16\"}", "Makes a vertical copy of your timeline for phones (TikTok, Shorts, Reels)."),
    ("sequence.makeVersion {\"aspect\":\"1:1\"}", "Makes a square copy of your timeline."),
    ("sequence.makeVersion {\"aspect\":\"4:5\"}", "Makes a portrait copy of your timeline."),
    ("app.newComp", "Opens the window for making a new timeline."),
    ("app.compSettings", "Opens the settings of the active timeline."),
    ("app.solidSettings", "Opens the window for making a new color clip."),
    ("app.projectSetup", "Opens the setup of a new project: its size, frame rate and look."),
    // ---- Settings and help
    ("app.keyboardShortcuts", "Opens this window, where you choose the keys for every action."),
    ("app.commandPalette", "Opens a search box where you type the name of any action or effect to use it."),
    ("app.find", "Puts the cursor in the Project panel's search box, to find a file by name."),
    ("app.about", "Shows the editor's version and credits."),
    ("help.docs {\"page\":\"help\"}", "Opens the user guide in your web browser. It works offline."),
    ("help.inAppTutorials", "Opens short lessons that walk you through the editor."),
    ("help.editView", "Opens help about editing clips on the timeline."),
    // ---- Layers and advanced
    ("layer.newText", "Adds a new text layer. Type straight in the viewer afterwards."),
    ("layer.newSolid", "Adds a new layer filled with one colour, for backgrounds or effects."),
    ("layer.newNull", "Adds an invisible helper layer that other layers can follow."),
    ("layer.newShape", "Adds a new empty shape layer for drawing shapes."),
    ("layer.newAdjustment", "Adds a layer whose effects change every layer below it."),
    ("layer.newCamera", "Adds a camera, to move through a 3D scene."),
    ("layer.newLight", "Adds a light to a 3D scene."),
    ("layer.settings", "Opens the settings of the selected layer."),
    ("layer.precompose", "Puts the selected layers into their own timeline, so you can treat them as one clip."),
    ("layer.openLayer", "Opens the selected layer in its own viewer."),
    ("layer.enableTimeRemap", "Lets you change the layer's speed over time with keyframes."),
    ("layer.timeReverse", "Plays the selected layer backwards."),
    ("layer.timeStretch", "Opens a box to make the selected layer play faster or slower."),
    ("layer.freezeFrame", "Holds the frame under the playhead for the whole layer, like a still picture."),
    ("layer.addMask", "Adds a mask to the selected layer: a shape that decides which part shows."),
    ("layer.mask.invert", "Swaps what the mask shows and hides."),
    ("layer.setSwitch {\"switch\":\"solo\"}", "Shows only the selected layers, hiding the others, while you work on them."),
    ("layer.setSwitch {\"switch\":\"lock\"}", "Locks the selected layers so they can't be changed by accident."),
    ("layer.setSwitch {\"switch\":\"threeD\"}", "Makes the selected layers 3D, so they can turn and move in depth."),
    ("layer.setSwitch {\"switch\":\"motionBlur\"}", "Turns motion blur on for the selected layers, so fast moves look natural."),
    ("layer.unlockAll", "Unlocks every layer."),
    ("layer.transform {\"op\":\"reset\"}", "Puts position, size, rotation and opacity of the selected layers back to their start values."),
    ("layer.transform {\"op\":\"fit\"}", "Resizes the selected layer to fit the frame."),
    ("layer.transform {\"op\":\"fitWidth\"}", "Resizes the selected layer to fill the frame's width."),
    ("layer.transform {\"op\":\"fitHeight\"}", "Resizes the selected layer to fill the frame's height."),
    ("layer.transform {\"op\":\"center\"}", "Moves the selected layer to the middle of the frame."),
    ("layer.transform {\"op\":\"flipH\"}", "Mirrors the selected layer left to right."),
    ("layer.transform {\"op\":\"flipV\"}", "Turns the selected layer upside down."),
    ("layer.centerAnchor", "Moves the selected layer's pivot point to its middle."),
    ("layer.arrange {\"to\":\"front\"}", "Moves the selected layers to the top of the stack, in front of everything."),
    ("layer.arrange {\"to\":\"back\"}", "Moves the selected layers to the bottom of the stack, behind everything."),
    ("layer.arrange {\"to\":\"forward\"}", "Moves the selected layers one step up in the stack."),
    ("layer.arrange {\"to\":\"backward\"}", "Moves the selected layers one step down in the stack."),
    ("layer.setBlendMode {\"step\":1}", "Switches the selected layers to the next blending mode, to try how they mix with the layers below."),
    ("layer.setBlendMode {\"step\":-1}", "Switches the selected layers to the previous blending mode."),
    ("layer.quality {\"quality\":\"best\"}", "Draws the selected layers at full quality."),
    ("layer.quality {\"quality\":\"draft\"}", "Draws the selected layers at lower quality, so previews are faster."),
    ("timeline.reveal.position", "Shows only the Position property of the selected layers in the timeline."),
    ("timeline.reveal.scale", "Shows only the Scale (size) property of the selected layers in the timeline."),
    ("timeline.reveal.rotation", "Shows only the Rotation property of the selected layers in the timeline."),
    ("timeline.reveal.opacity", "Shows only the Opacity (see-through) property of the selected layers in the timeline."),
    ("timeline.reveal.anchor", "Shows only the Anchor Point (pivot) of the selected layers in the timeline."),
    ("timeline.reveal.effects", "Shows only the effects of the selected layers in the timeline."),
    ("timeline.reveal.masks", "Shows only the masks of the selected layers in the timeline."),
    ("timeline.reveal.levels", "Shows the audio volume of the selected layers; press twice to see the sound wave."),
    ("timeline.reveal.waveform", "Shows the sound wave of the selected layers in the timeline."),
    (
        "track.followObject",
        "Makes the selected title, sticker, image or shape follow something moving in the clip under it: draw a box around it in the viewer.",
    ), // Hollistic
    ("track.motion", "Follows a moving spot in the video, so a title or effect can stick to it."),
    ("track.stabilize", "Removes camera shake by following a spot and holding it still."),
    ("track.warpStabilizer", "Smooths out shaky handheld footage automatically."),
    ("track.camera", "Works out how the camera moved, so you can add 3D text or objects that sit in the scene."),
    ("viewer.nudge.up", "Moves the selected layers one pixel up."),
    ("viewer.nudge.down", "Moves the selected layers one pixel down."),
    ("viewer.nudge.left", "Moves the selected layers one pixel left."),
    ("viewer.nudge.right", "Moves the selected layers one pixel right."),
    ("viewer.nudge.up10", "Moves the selected layers ten pixels up."),
    ("viewer.nudge.down10", "Moves the selected layers ten pixels down."),
    ("viewer.nudge.left10", "Moves the selected layers ten pixels left."),
    ("viewer.nudge.right10", "Moves the selected layers ten pixels right."),
];

/// Text for whole families of entries that differ by a parameter: `{label}` is the entry's label
/// (without a trailing "..."). Used when [`DESCRIPTIONS`] has no entry for the exact one.
pub const TEMPLATES: &[(&str, &str)] = &[
    ("window.panel", "Shows the {label} panel, or brings it to the front if it is already open."),
    ("window.workspace", "Switches to the \"{label}\" workspace: a saved arrangement of panels for one kind of work."),
    ("app.settings", "Opens the {label} page of Settings."),
    ("prefs.open", "Opens the {label} page of Settings."),
    ("edit.label", "Gives the selected items the {label} label colour, so they are easy to spot."),
    ("layer.setBlendMode", "Sets how the selected layers mix with the layers below them to \"{label}\"."),
    ("layer.addTextAnimator", "Adds a text animator for {label}, so each letter or word can change on its own."),
    ("layer.applyTextPreset", "Animates the selected text with the \"{label}\" style."),
    ("layer.trackMatte", "Uses another layer to decide which parts of the selected layer show: {label}."),
    ("layer.mask.mode", "Sets how the selected mask combines with the others: {label}."),
    ("layer.quickSetAnchor", "Moves the selected layer's pivot point to its {label}."),
    ("layer.setTransform", "Opens a box to type an exact {label} value for the selected layers."),
    ("layer.setSwitch", "Turns the {label} switch on or off for the selected layers."),
    ("layer.frameBlending", "Sets how in-between frames are made when the layer's speed changes: {label}."),
    ("layer.new3dPrimitive", "Adds a 3D {label} to the scene."),
    ("view.3d", "Looks at the 3D scene from the {label} view."),
    ("view.simulateOutput", "Shows the picture as it would look on {label}."),
    ("view.panelBackground", "Sets the viewer's background colour to {label}."),
    ("view.layout", "Splits the viewer into {label}."),
    ("view.res", "Sets the viewer's preview quality to {label}."),
    ("edit.purge", "Frees memory or disk space by clearing {label}."),
    ("file.createProxy", "Makes a smaller stand-in file ({label}) for the selected footage, so editing is faster."),
    ("file.findMissing", "Shows which {label} the project is missing."),
    ("help.docs", "Opens the {label} pages."),
    ("keys.selectLabelGroup", "Selects keyframes with the same label colour: {label}."),
    ("sequence.makeVersion", "Makes a {label} copy of your timeline."),
    ("layer.autoReframe", "Keeps the main subject in frame as the video changes shape: {label}."),
    ("text.addSelector", "Adds a {label} selector to the text animator, to choose which letters it affects."),
    ("layer.create", "{label}: makes new layers or keyframes from the selected layer."),
    ("tool", "Picks the {label}."),
];

/// The hand-written table resolved by binding key (parameters in canonical order).
fn table() -> &'static HashMap<String, &'static str> {
    static T: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    T.get_or_init(|| DESCRIPTIONS.iter().map(|(k, d)| (canonical(k), *d)).collect())
}

/// A table key (`id` or `id {json}`) as a binding key.
pub fn canonical(key: &str) -> String {
    match key.split_once(' ') {
        Some((id, json)) => match serde_json::from_str::<Value>(json) {
            Ok(p) => binding_key(id, &p),
            Err(_) => key.to_string(),
        },
        None => key.to_string(),
    }
}

/// The command id of a table key.
pub fn key_id(key: &str) -> &str {
    key.split_once(' ').map_or(key, |(id, _)| id)
}

/// A label as shown in a sentence: no trailing "..." and no keyboard hint in brackets.
fn clean_label(label: &str) -> String {
    let l = label.trim().trim_end_matches('…').trim_end_matches("...").trim();
    let l = match l.rfind(" (") {
        Some(i) if l.ends_with(')') && l[i..].chars().any(|c| c.is_ascii_uppercase()) && i > 0 => &l[..i],
        _ => l,
    };
    l.to_string()
}

/// The plain-language explanation of an action: hand-written, a family template, or a sentence
/// built from its label and menu path. Never empty, never an id or JSON.
pub fn explain(b: &Bindable) -> String {
    let key = binding_key(&b.command, &b.params);
    if let Some(d) = table().get(&key) {
        return (*d).to_string();
    }
    let label = clean_label(&b.label);
    let label = if label.is_empty() { "This action".to_string() } else { label };
    // A family template: the id itself, or its prefix (`view.3d.front` → `view.3d`, `tool.x` → `tool`).
    let id = b.command.as_str();
    let template = TEMPLATES.iter().find(|(k, _)| *k == id).or_else(|| {
        let mut prefix = id;
        while let Some((head, _)) = prefix.rsplit_once('.') {
            if let Some(t) = TEMPLATES.iter().find(|(k, _)| *k == head) {
                return Some(t);
            }
            prefix = head;
        }
        None
    });
    // A parameterless entry of a family whose template expects a choice reads oddly; only use
    // templates for entries with parameters, or for the `tool` family.
    if let Some((_, t)) = template
        && (!b.params.is_null() || id.starts_with("tool.") || id.starts_with("view.3d.") || id.starts_with("view.res."))
    {
        return t.replace("{label}", &label);
    }
    // Without parameters, a hand-written text for the command itself still fits a variant.
    if let Some(d) = table().get(id)
        && b.params.is_null()
    {
        return (*d).to_string();
    }
    generated(&label, &b.label, &b.path)
}

/// The fallback sentence: the action's name and where it lives in the menus.
fn generated(label: &str, raw_label: &str, path: &[String]) -> String {
    let dialog = raw_label.trim_end().ends_with("...") || raw_label.trim_end().ends_with('…');
    let menu: Vec<&str> = path.iter().map(String::as_str).filter(|p| !p.is_empty() && *p != "Commands").collect();
    let mut s = format!("Runs \"{label}\".");
    if dialog {
        s.push_str(" A window opens first so you can choose the settings.");
    }
    if menu.is_empty() {
        s.push_str(" It isn't in the menus, so a key is the quickest way to reach it.");
    } else {
        s.push_str(&format!(" You can also find it in the menus under {}.", menu.join(" › ")));
    }
    s
}

/// Whether the search `query` finds an action: every word of it in the name, the explanation,
/// the menu path or the key names (`shown`: how its keys are written on screen), or the query
/// read as a key combination (`ctrl+k`) naming one of its keys. Ctrl and Cmd are the same key
/// outside macOS.
pub fn matches(b: &Bindable, keys: &[String], shown: &[String], explanation: &str, query: &str) -> bool {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return true;
    }
    if q.contains('+') && q.len() > 1 && same_key_in(keys, &q) {
        return true;
    }
    let hay = format!("{} {} {} {} {}", b.label, explanation, b.path.join(" "), keys.join(" "), shown.join(" ")).to_lowercase();
    q.split_whitespace().all(|w| hay.contains(w))
}

/// `true` when the key text `q` names one of `keys` (Ctrl and Cmd alike outside macOS).
pub fn same_key_in(keys: &[String], q: &str) -> bool {
    let Some(want) = normalize(q) else { return false };
    let unify = |k: &str| if cfg!(target_os = "macos") { k.to_string() } else { k.replace("Ctrl+", "Cmd+") };
    let want = unify(&want);
    keys.iter().any(|k| unify(k) == want)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shortcuts::{Keymaps, ShortcutTable, UiCommand};

    fn table_all() -> ShortcutTable {
        ShortcutTable::build(&Keymaps::default(), &[UiCommand { id: "tool.hand".into(), label: "Hand Tool".into(), shortcut: Some("H".into()), scope: None }])
    }

    /// Every action yields a non-empty explanation without ids or JSON in it.
    #[test]
    fn every_registered_command_has_a_plain_explanation() {
        let t = table_all();
        for b in &t.bindables {
            let e = explain(b);
            assert!(!e.trim().is_empty(), "{} has no explanation", b.key);
            assert!(!e.contains('{') && !e.contains('}'), "{}: {e}", b.key);
            if b.command.contains('.') {
                assert!(!e.contains(&b.command), "{} shows its id: {e}", b.key);
            }
            assert!(CATEGORIES.contains(&category(b)), "{}", b.key);
        }
        // Commands outside the table (journal-less ones) still explain.
        for c in crate::command_specs() {
            let b = Bindable {
                key: c.id.into(),
                command: c.id.into(),
                params: Value::Null,
                label: c.label.into(),
                path: vec!["Commands".into()],
                scope: "Application".into(),
                defaults: vec![],
            };
            assert!(!explain(&b).trim().is_empty(), "{}", c.id);
        }
    }

    /// The hand-written table names only actions that exist (or that another change adds), with
    /// no duplicates; and it covers the most used actions.
    #[test]
    fn the_description_table_has_no_unknown_ids() {
        let t = table_all();
        let ids: std::collections::HashSet<String> = crate::command_specs().iter().map(|c| c.id.to_string()).collect();
        let keys: std::collections::HashSet<String> = t.bindables.iter().map(|b| binding_key(&b.command, &b.params)).collect();
        let ui_ids: Vec<&str> = vec![];
        let mut seen = std::collections::HashSet::new();
        let mut unknown = vec![];
        for (k, d) in DESCRIPTIONS {
            assert!(seen.insert(canonical(k)), "{k} is in the table twice");
            assert!(!d.trim().is_empty(), "{k}");
            let id = key_id(k);
            if PENDING_IDS.contains(&id) || ui_ids.contains(&id) {
                continue;
            }
            // A frontend command (tools, timeline keys…) is a bindable of the UI's table; the
            // ui-egui test checks those. Here: engine commands and menu entries.
            let ui_only = id.starts_with("tool.")
                || id.starts_with("viewer.")
                || id.starts_with("time.arrow.")
                || id.starts_with("playback.preview.")
                || matches!(id, "playback.ramPreview" | "playback.stop")
                || id.starts_with("timeline.") && !ids.contains(id)
                || id.starts_with("view.") && !ids.contains(id)
                || id.starts_with("window.") && !ids.contains(id)
                || id.starts_with("footage.panel")
                || matches!(id, "app.home" | "app.newComp" | "app.compSettings" | "app.solidSettings" | "markers.dialog");
            if ui_only {
                continue;
            }
            let ok = if k.contains(' ') { keys.contains(&canonical(k)) } else { ids.contains(id) || keys.contains(id) };
            if !ok {
                unknown.push(*k);
            }
        }
        assert!(unknown.is_empty(), "unknown ids in the description table: {unknown:?}");
        assert!(DESCRIPTIONS.len() >= 250, "only {} hand-written explanations", DESCRIPTIONS.len());
        for (k, _) in TEMPLATES {
            assert!(*k == "tool" || ids.contains(*k) || k.contains('.') && ids.iter().any(|i| i.starts_with(&format!("{k}."))), "template {k}");
        }
    }

    #[test]
    fn families_and_fallbacks_read_as_sentences() {
        let t = table_all();
        let panel = t.bindables.iter().find(|b| b.command == "window.panel" && b.label == "Timeline").expect("Window ▸ Timeline");
        assert_eq!(explain(panel), "Shows the Timeline panel, or brings it to the front if it is already open.");
        let b = Bindable {
            key: "x.y".into(),
            command: "x.y".into(),
            params: Value::Null,
            label: "Do Something...".into(),
            path: vec!["Layer".into(), "More".into()],
            scope: "Application".into(),
            defaults: vec![],
        };
        let e = explain(&b);
        assert!(e.starts_with("Runs \"Do Something\".") && e.contains("A window opens") && e.contains("Layer › More"), "{e}");
        assert_eq!(category_of("clip.split"), "Clips");
        assert_eq!(category_of("playback.toggle"), "Playback");
        assert_eq!(category_of("tool.pen"), "Tools");
        assert_eq!(category_of("window.panel"), "View & panels");
        assert_eq!(category_of("layer.newText"), "Advanced / layers");
    }

    #[test]
    fn search_by_name_description_and_key() {
        let t = table_all();
        let split = t.bindables.iter().find(|b| b.key == "clip.split").expect("Split Clip");
        let keys = t.keys.get(&split.key).cloned().unwrap_or_default();
        let e = explain(split);
        assert!(matches(split, &keys, &[], &e, "split clip"));
        assert!(matches(split, &keys, &[], &e, "removing a part"), "by explanation");
        assert!(!matches(split, &keys, &[], &e, "volume"));
        let save = t.bindables.iter().find(|b| b.key == "file.save").expect("Save");
        let keys = t.keys.get(&save.key).cloned().unwrap_or_default();
        assert!(keys.contains(&"Cmd+S".to_string()), "{keys:?}");
        let e = explain(save);
        assert!(matches(save, &keys, &[], &e, "cmd+s"));
        if !cfg!(target_os = "macos") {
            assert!(matches(save, &keys, &[], &e, "ctrl+s"), "Ctrl is Cmd outside macOS");
        }
        assert!(!matches(save, &keys, &[], &e, "ctrl+shift+s"));
    }
}
