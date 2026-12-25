# Voice Isolation: evaluation

How Voice Isolation (AI ▸ Isolate Voice, the Voice Isolation audio effect) is
measured, so the choice between Fast and Best rests on numbers as well as listening.

## Running it

Voice Isolation on one file:

```
effectcraft-cli audio-isolate in.wav out.wav [--mode fast|best|music] [--amount 0-100]
    [--output voice|background|both] [--dereverb 0-100]
```

It runs the effect's own render (30-second chunks with the effect's context on both sides, as
the processed-audio cache does) and then the live mix, through the ML worker that
`effectcraft-cli ai-check` finds (next to the CLI, or `EFFECTCRAFT_ML_WORKER`). Input: mono or
stereo WAV, 16 / 24 / 32-bit PCM or 32 / 64-bit float. Output: a 32-bit float WAV at the input's
rate and channel count. Amount 0 with Output Voice or Background writes the input unchanged and
needs no worker. A missing model is named in the error; nothing is downloaded.

The evaluation:

```
effectcraft-cli audio-isolate eval --clean DIR [--noise DIR] [--music DIR] --out DIR
```

- `--clean`: WAV files of clean speech (your own recordings).
- `--noise`, `--music`: WAV files of noise or music without speech (at least one of them).
- No dataset is fetched. Use your own files, or download a public set yourself first.

For every clean take, every interferer type and every SNR in 0, 5 and 10 dB, `eval` mixes the
take with one of the type's files (picked and offset with a fixed seed, looped to the take's
length, scaled to the SNR). It runs each mix as is (`input`), through Fast and through Best, and
writes `<out>/<take>-<type>-<snr>db/{clean,input,fast,best}.wav` for A/B listening, plus
`<out>/results.tsv`.

With `--restore` (both forms), Voice Isolation's Restore runs too: Sidon rebuilds the separated
voice in the ML worker (a CUDA GPU; its weights must already be installed: Restore never
downloads them). In `eval` it adds two
methods: `sidon` (the mix through Sidon alone, no isolation)
and `best_restore` (Best with Restore). Without `--restore` their columns read `n/a`.

## The metrics

| Column | Meaning |
|---|---|
| `*_si_sdr` | Scale-invariant signal-to-distortion ratio of the result against the clean take (dB, both mono and zero-mean; a perfect result reads 100) |
| `*_si_sdri` | Its improvement over the input mix (dB) |
| `*_ecapa` | ECAPA speaker similarity (−1 … 1) of the result to the clean take: the worker's `similarity`, model `ecapa-voxceleb` |
| `*_s_per_min` | Wall-clock seconds per minute of audio (the first mix's times include starting the worker or loading Sidon and the models: compare the later rows, on an otherwise idle machine) |

`n/a` means the method failed (the reason is printed) or the voice model isn't installed.

## The acceptance rule

Printed per mix type after the table:

- **Music under dialogue:** Best beats Fast by at least 3 dB SI-SDR (the mean over the music
  mixes). 
- **Every type:** every result's ECAPA similarity is at least the input mix's: isolation must
  not make the voice sound like someone else. Restore's drift shows in `best_restore_ecapa`.
- **With `--restore`, every type:** Best beats the Sidon-only path (the mean SI-SDR difference
  is above 0 dB).

## Dereverb

Dereverb (0-100 %) is part of the render: the voice is also run through a spectral dereverb
(late reverberation predicted 50 ms ahead from the band's reverberation time, estimated blind
from the recording's free decays) and both are cached, so the slider blends them live. On
synthetic speech in the built-in Hall impulse response (2.4 s), the direct-to-reverberant ratio
rises from −2.9 dB to +3.3 dB (+6.2 dB); dry speech changes by less than 0.01 dB.

## Comparing the separators (`bench`)

```
effectcraft-cli audio-isolate bench --clean DIR --out DIR [--music DIR] [--seconds S]
    [--clip FILE] [--clip-start S] [--clip-seconds S] [--only fast,music,best,clearvoice,music_cv]
```

The installed separators side by side, through the ML worker (nothing is downloaded): `fast`
(DeepFilterNet3: Fast), `music` (the vocals network alone: Music), `best` (the network, then
ClearVoice's denoiser in the worker: Best), `clearvoice` (ClearVoice's denoiser alone) and
`music_cv` (the network, then ClearVoice, on this run's `music` stem: `--only music_cv` runs `music` too). The clean takes (`--clean`, the first `--seconds`, 20 by
default) go over a generated sustained-chord bed and each `--music` file at 0 / -6 / -12 dB, and
into generated pink noise, babble (the other takes) and room tone at +6 / 0 / -6 dB; a generated
sung line goes over the music beds. Each result is scored against the clean voice: SI-SDR, the
voice left in Output Background (dB, lower is better), spectral flatness and the 3-8 kHz share
against the clean voice's (dB; below 0 is duller). `--clip` adds a recording without a reference
(a WAV or a movie's first audio track, read only): the voice's level, Background's projection on
the path's own voice, flatness and the 3-8 kHz share against the mix. Writes
`<out>/<mix>/{clean,input,<path>}.wav`, `<out>/results.tsv` and `<out>/summary.md`.
