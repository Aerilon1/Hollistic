# Captions, translation and dubbing

Hollistic can listen to the speech in your video and write captions for you, translate them into
English, and even make an English voice-over. All of this runs on your own computer; nothing is
uploaded. These tools use AI add-ons: when one isn't on your computer yet, the tool shows a
**Download** button with its size right where you need it (see [AI add-ons and downloads](ai-add-ons.md)).

## Auto captions

1. Select the clips with speech (or select nothing to caption the whole video).
2. Click **Captions** on the timeline's toolbar, or choose **AI ▸ Auto Captions...**
   (Alt+C). You can also right-click a clip and choose **Auto Captions…**.
3. In the **Auto Captions** window, pick:
   - **Theme**: how the captions look.
   - **Length**: **Long** lines, **Short** lines (good for vertical videos) or a **Single word**
     at a time.
   - **Language**: leave it on **Detect**, or pick the language that is spoken.
4. Click **Generate**.

The captions appear on their own caption track above your video, a few at a time while Hollistic
works. **Undo** removes them all in one go.

**▸ Advanced** has more choices: the caption **Look** (for example **Karaoke**, **Box** or
**Glow**), which speech model to use, and a **Names** box where you can type names and unusual
words so they are spelled right.

### If you already have the script

In the **Auto Captions** window, under **I have the script**, paste your text (or click
**Open .txt…**) and click **Time to the speech**. Hollistic times your own words to what is said.

## Fixing and styling captions

Open **Window ▸ Captions**. The **Captions** tab shows all the words: click a word to jump
there, double-click a caption to correct it (press **Enter** to keep the change). Words Hollistic
wasn't sure about are shown in orange. The **Style** tab changes how the captions look. On the timeline, right-click a
caption to split it, merge it with the next one, or emphasise a word.

To cut the video itself by its words, use the Transcript panel: **Open Transcript** on the
**Captions** tab, or **Window ▸ Transcript** (see [Editing by the words](transcript.md)). It
uses the same transcript as your captions, so nothing is transcribed twice.

## Saving captions as a file

To upload captions separately (to YouTube, for example), choose
**File ▸ Export Captions...** and save an `.srt` file. The **Settings** tab of the
Captions panel can also save VTT, ASS and plain text.

**File ▸ Import ▸ Captions...** brings in an `.srt` or `.vtt` file, or a `.txt` script.

## Translate to English

After you have made captions in another language, open **Auto Captions**, open **▸ Advanced** and
click **Translate to English…** (the same button is on the **Settings** tab of the Captions panel).
Hollistic adds a second caption track with the English words above the original one.

Translation only goes *into* English. It needs the **Translate to English** add-on (about 3 GB); if
it isn't on your computer yet, a **Get Translate to English** button sits next to
**Translate to English…**, and **AI Add-ons** opens when you try it.

## Hear your captions spoken

**AI ▸ Read Text Aloud...** speaks the captions with an English voice, each at its own time, so you
can write a voice-over instead of recording it. See
[Let Hollistic read your text](voice-over.md#let-hollistic-read-your-text).

## Dub to English

Dubbing replaces the speech with an English voice that reads the translated captions.

1. Choose **AI ▸ Dub to English...** (or right-click a clip with sound).
2. Choose whether to dub **the selected clip** or **the whole sequence**.
3. Pick a **Voice** and a **Speed**.
4. Leave **Keep the background sound (music, room)** on to keep the music and noise under the
   new voice.
5. Click **Start**.

The English voice goes on a new audio track named *English dub*. If the **English voice** add-on
isn't on your computer yet, the window shows a **Download** button with its size (it also gets the
**Translate to English** add-on it needs).

Dub to English works in the clip timeline (the **Edit** view).
