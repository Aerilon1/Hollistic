# Recording and cleaning up a voice-over

Record your voice from a microphone straight onto the timeline, then make it sound finished in one
step: as loud as YouTube videos, less background noise, shorter pauses, and a fuller, clearer voice.

## Record a voice-over

1. Put the playhead where the voice-over should start.
2. Click **Record** on the timeline's toolbar (when the window is narrow it is in the menu behind
   the **...** button at the toolbar's end). You can also right-click an empty part of the timeline
   and choose **New ▸ Voice-Over (Record)…**, choose **Clip ▸ Record Voice-Over...**,
   or press Alt+Shift+V.
3. Pick your microphone under **Microphone**. The first time, the one Windows uses is chosen; after
   that Hollistic remembers your last choice. If you just plugged one in, click **Refresh**.
4. Choose the options below (all of them start ticked).
5. Click **Record** (or press Enter). Watch the level bar while you talk: it should reach the yellow
   part but not the red. If it says **Too loud**, move back from the microphone or turn its level
   down, then record again.
6. Click **Stop** (or press Enter or Esc). **Pause** stops for a moment, **Discard** throws the take
   away.

The options:

- **Count down 3-2-1 before recording**: three seconds to get ready. Nothing said during the
  countdown is kept.
- **Play the video while I record (from the playhead)**: talk along with the picture.
- **Mute timeline sound while recording**: keeps the video's sound from your speakers out of the
  microphone. You can untick it if you wear headphones.

The recording goes on the timeline where you started, on the first sound track that is empty at
that spot, so it never covers or moves your other clips. It is selected, ready for the next step.
**Edit ▸ Undo** (Ctrl+Z) takes it off the timeline again.

Then click **Clean Up Voice…** in the recorder to clean the new recording up right away, or
**Record another** for the next take.

### Where the recordings are saved

Each recording is a WAV file named `Voice-over 1.wav`, `Voice-over 2.wav` and so on, in a
`Voice-overs` folder next to your saved project. If the project isn't saved yet, the recorder says
which folder it uses instead (Hollistic's own data folder). Save the project first if you want the
recordings next to it.

### If something goes wrong

- **No microphone found**: plug one in or switch it on, then click **Refresh**.
- **Windows is blocking the microphone**: open the Windows Settings app, go to Privacy & security >
  Microphone, turn on "Microphone access" and "Let desktop apps access your microphone", then try
  again.
- **Another app is using the microphone**: close the other app (a call or another recorder), then try
  again.
- If the microphone is unplugged or the disk fills up while you record, the recording stops and
  everything up to that moment is kept and put on the timeline.
- If Hollistic closes while you record, the file is saved every second, so you lose at most the last
  second. Find it in the `Voice-overs` folder and bring it in with **File ▸ Import Media...**.

## Let Hollistic read your text

You don't need a microphone for a voice-over: type the words and Hollistic says them.

1. Write the words as titles on the timeline, or as captions: right-click the caption track and choose
   **Add Caption Here**, or bring in a subtitle file with **File ▸ Import ▸ Captions...**.
2. To read titles, select them. Then choose **AI ▸ Read Text Aloud...** (it is also in the
   right-click menu of a title; the **Read Aloud…** button on the **Settings** tab of the Captions
   panel does the same).
3. Choose **the selected text** or **the captions**, a **Voice** and a **Speed**.
4. If the voice gets a name wrong, write how it should sound under **Names it says wrong**, one per
   line: `Cai Lun = Tsai Loon`. The words on screen stay as you wrote them.
5. Click **Start**. You can close the window and carry on working: the bar at the top right shows how
   far it is, and a click on it opens the Progress panel, where you can cancel.

The voice goes on an audio track named *Voice-over*, each line starting where its caption or title
starts. A line that is too long for its place is spoken a little faster. Change the words and do it
again to replace the voice-over; until you close Hollistic, only the changed lines are spoken again.
The voices speak English, and they work on any computer; no NVIDIA graphics card is needed.

## Clean up a voice

**Clean Up Voice** does the usual routine for a voice recording in one go: loudness, noise
reduction, removing silences and EQ.

1. Select the voice clip, or a video clip with sound. With nothing selected it works on every clip
   with sound.
2. Click **Clean Up Voice** on the timeline's toolbar (or in the menu behind its **...** button). It
   is also in the clip's right-click menu and in **AI ▸ Clean Up Voice...**.
3. Click **Recommended** to tick everything, or tick what you want (see below).
4. Click **▶ Preview** to hear 6 seconds around the playhead cleaned up, without changing anything.
   Tick **Hear the original** while it plays to switch between before and after at the same spot.
   The preview doesn't cut the silences; the red parts on the timeline show those.
5. Click **Clean Up** (or press Enter). A progress bar shows while it works; **Cancel** stops it and
   changes nothing.
6. When it is done, click **Play** and tick **Hear the original** to compare the whole clip before
   and after.

Everything Clean Up Voice did is one step to undo.

What each choice does:

- **Match YouTube loudness**: makes the voice as loud as most YouTube videos (−14 LUFS), with the
  peaks kept a little under the limit so nothing clips after you export. **Podcast** and
  **Broadcast** are quieter targets for those places.
- **Reduce background noise**: learns the hiss or hum from the quietest half second and turns it
  down. **Strength** sets how much. To choose the quiet part yourself, mark a range (B and N)
  around a moment where nobody talks and click **Use my selection as the noise sample**.
- **Remove silences**: shortens pauses longer than **Pauses longer than**, keeping
  **Leave this much of each pause** of each. The parts that will be cut show in red on the timeline
  while you move the sliders. If it cuts too much, move **Counts as silence below** to the left.
  Picture and sound are cut together.
- **Low roll-off (removes rumble)**, **Bass boost** and **Treble boost**: the voice EQ.
  **Studio voice** ticks all three at amounts that suit most voices.

### Change it later

The shortened pauses are ordinary cuts you can trim back. Noise, EQ and loudness are effects named
**Clean Up Voice: Noise**, **Clean Up Voice: EQ** and **Clean Up Voice: Loudness** in
**Effect Controls**: change or switch them off there. Running Clean Up Voice again replaces them.

### AI voice isolation

Under **Reduce background noise** you can choose **AI voice isolation** instead of learning the
noise from a quiet part. It removes music, other voices and loud noise better. It needs the free
Voice Isolation add-on (see [AI add-ons and downloads](ai-add-ons.md)); until that is installed the
choice is grayed out.
