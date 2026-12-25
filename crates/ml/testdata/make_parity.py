"""Builds the speech fixtures and `parity.json` for the ML worker's parity tests.

Run once by hand, in a throwaway virtual environment outside the repository (CPU torch is fine):

    uv venv parity-venv --python 3.11
    uv pip install --python parity-venv/Scripts/python.exe \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match \
        torch==2.8.0 torchaudio==2.8.0 speechbrain==1.1.1 faster-whisper==1.2.1 soundfile numpy pyarrow
    parity-venv/Scripts/python.exe -I make_parity.py \
        --librispeech <validation-00000-of-00001.parquet> \
        --librivox <heat_doolittle_ac_64kb.mp3> \
        --ecapa <folder with embedding_model.ckpt> \
        --whisper <faster-whisper large-v3-turbo (CTranslate2) folder> \
        --mms <torchaudio MMS_FA model.pt>

Only pip packages are imported. The sources (see README.md) are checked against their SHA-256
before use. Outputs, next to this script: `speech_a.wav`, `speech_b.wav` (16 kHz mono PCM16) and
`parity.json`. Everything in `parity.json` is computed from the WAV files as written (read back as
int16 / 32768), so the Rust side reads exactly the same samples. Big arrays are subsampled and
summarised (count, mean, std, min, max) to keep the file small.
"""

import argparse
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 16000

SOURCES = {
    # LibriSpeech dev-clean (CC BY 4.0) through the Hugging Face test copy
    # hf-internal-testing/librispeech_asr_dummy, clean/validation-00000-of-00001.parquet.
    "librispeech": "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603",
    # LibriVox "Heat" (H. Doolittle) read by Annie Coleman, Short Poetry Collection 001
    # (public domain): archive.org/download/short_poetry_001_librivox/heat_doolittle_ac_64kb.mp3
    "librivox": "00963db8c19122f6c8193bd0deade42449e73ab47b9d850410dcbd70d7d9eb90",
}

# speech_a: speaker 1272, utterances 1272-128104-0000 … 0003 back to back (~33 s: crosses a
# 30 s Whisper window).
A_UTTERANCES = ["1272-128104-0000", "1272-128104-0001", "1272-128104-0002", "1272-128104-0003"]
# speech_b: a different (female) reader, seconds 10.6 … 21.4 of the LibriVox file (the poem, no
# announcement).
B_SPAN = (10.6, 21.4)
# The halves of speech_a compared with each other and with speech_b (sample indices).
A_SPLIT = 16 * RATE


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r(x, digits=6):
    """A float rounded to `digits` significant digits (JSON size)."""
    x = float(x)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return float(f"{x:.{digits}g}")


def rl(a, digits=6):
    return [r(v, digits) for v in np.asarray(a, dtype=np.float64).ravel()]


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {"count": int(a.size), "mean": r(a.mean(), 9), "std": r(a.std(), 9), "min": r(a.min(), 9), "max": r(a.max(), 9)}


def frames(a, step):
    """Every `step`-th row of a (frames, bins) array, with the row indices."""
    a = np.asarray(a)
    idx = list(range(0, a.shape[0], step))
    return {"step": step, "index": idx, "rows": [rl(a[i]) for i in idx]}


def write_pcm16(path, x):
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 32767 / 32768)
    sf.write(path, np.round(x * 32768).astype(np.int16), RATE, subtype="PCM_16")


def read_wav(path):
    pcm, sr = sf.read(path, dtype="int16", always_2d=False)
    assert sr == RATE and pcm.ndim == 1
    return pcm.astype(np.float32) / 32768.0


# -- fixtures ---------------------------------------------------------------------------------


def build_fixtures(args):
    import pyarrow.parquet as pq
    from faster_whisper.audio import decode_audio

    for key, path in (("librispeech", args.librispeech), ("librivox", args.librivox)):
        got = sha256(path)
        if got != SOURCES[key]:
            sys.exit(f"{path}: SHA-256 {got}, expected {SOURCES[key]}")
    rows = {row["id"]: row for row in pq.read_table(args.librispeech).to_pylist()}
    parts, texts = [], []
    for uid in A_UTTERANCES:
        row = rows[uid]
        a, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == RATE and row["speaker_id"] == 1272
        parts.append(a)
        texts.append(row["text"])
    write_pcm16(os.path.join(HERE, "speech_a.wav"), np.concatenate(parts))
    # PyAV (FFmpeg) decodes the MP3 and resamples it to 16 kHz mono.
    b = decode_audio(args.librivox, sampling_rate=RATE)
    write_pcm16(os.path.join(HERE, "speech_b.wav"), b[int(round(B_SPAN[0] * RATE)) : int(round(B_SPAN[1] * RATE))])
    return {"speech_a": {"utterances": A_UTTERANCES, "lengths": [len(p) for p in parts], "text": " ".join(texts)}}


# -- ECAPA (speechbrain) ------------------------------------------------------------------------


def ecapa_section(args, a, b):
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization

    ckpt = os.path.join(args.ecapa, "embedding_model.ckpt")
    fbank = Fbank(n_mels=80).eval()
    norm = InputNormalization(norm_type="sentence", std_norm=False).eval()
    model = ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    # Layer summaries for debugging a port: mean/std of every block's output on speech_b.
    taps = {}

    def hook(name):
        def f(_m, _i, out):
            taps[name] = out.detach()

        return f

    for i, blk in enumerate(model.blocks):
        blk.register_forward_hook(hook(f"blocks.{i}"))
    model.mfa.register_forward_hook(hook("mfa"))
    model.asp.register_forward_hook(hook("asp"))
    model.asp_bn.register_forward_hook(hook("asp_bn"))

    def embed(x):
        with torch.no_grad():
            w = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
            feats = fbank(w)
            normed = norm(feats, torch.ones(1))
            emb = model(normed, torch.ones(1))
        return feats[0].numpy(), normed[0].numpy(), emb.squeeze().numpy().astype(np.float64)

    clips = {"a": a, "a_first": a[:A_SPLIT], "a_second": a[A_SPLIT:], "b": b}
    out = {}
    for name, x in clips.items():
        feats, normed, emb = embed(x)
        out[name] = {"frames": int(feats.shape[0]), "embedding": rl(emb, 7), "norm": r(np.linalg.norm(emb), 9)}
        if name in ("a", "b"):
            out[name]["fbank"] = {"stats": stats(feats), "binMean": rl(feats.mean(axis=0), 7), **frames(feats, 40 if name == "a" else 20)}
            out[name]["normed"] = {"stats": stats(normed), **frames(normed, 97)}
        if name == "b":
            out[name]["layers"] = {k: {"shape": list(v.shape), **stats(v.numpy()), "head": rl(v.numpy().reshape(v.shape[0], v.shape[1], -1)[0, :8, 0], 7)} for k, v in taps.items()}
    names = list(clips)
    embs = {n: np.array(out[n]["embedding"], dtype=np.float64) for n in names}
    cos = {f"{x}|{y}": r(embs[x] @ embs[y] / (np.linalg.norm(embs[x]) * np.linalg.norm(embs[y])), 9) for i, x in enumerate(names) for y in names[i + 1 :]}
    return {
        "model": {"file": "embedding_model.ckpt", "sha256": sha256(ckpt), "size": os.path.getsize(ckpt)},
        "config": {
            "fbank": {"sampleRate": RATE, "nFft": 400, "winLength": 400, "hop": 160, "window": "hamming(periodic)", "center": True, "padMode": "constant", "nMels": 80, "fMin": 0, "fMax": 8000, "power": 2, "mel": "2595*log10(1+f/700), symmetric triangles", "amin": 1e-10, "topDb": 80.0},
            "norm": "sentence mean over frames (std_norm off)",
            "spans": {"a_first": [0, A_SPLIT], "a_second": [A_SPLIT, len(a)]},
        },
        "clips": out,
        "cosine": cos,
    }


# -- Whisper (faster-whisper, large-v3-turbo) ---------------------------------------------------


def whisper_section(args, a):
    from faster_whisper import WhisperModel
    from faster_whisper.feature_extractor import FeatureExtractor
    from faster_whisper.tokenizer import Tokenizer

    fe = FeatureExtractor(feature_size=128)
    window = np.zeros(30 * RATE, dtype=np.float32)
    window[: min(len(a), len(window))] = a[: len(window)]
    mel = fe(window, padding=0).T  # (3000 frames, 128 bins)
    mel_full = fe(a, padding=160).T  # faster-whisper's own call: the whole clip, max over all

    model = WhisperModel(args.whisper, device="cpu", compute_type="float32")
    lang, lang_p, all_p = model.detect_language(a)
    opts = dict(language="en", task="transcribe", beam_size=1, best_of=1, temperature=[0.0], condition_on_previous_text=False, word_timestamps=True, vad_filter=False, without_timestamps=False)
    segments, info = model.transcribe(a, **opts)
    segs = []
    for s in segments:
        segs.append({
            "start": r(s.start), "end": r(s.end), "text": s.text, "tokens": list(map(int, s.tokens)),
            "avgLogprob": r(s.avg_logprob), "compression": r(s.compression_ratio), "noSpeech": r(s.no_speech_prob),
            "words": [{"word": w.word, "start": r(w.start), "end": r(w.end), "p": r(w.probability, 4)} for w in (s.words or [])],
        })
    tok = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="en")
    text = "".join(s["text"] for s in segs).strip()
    cfg_path = os.path.join(args.whisper, "config.json")
    cfg = json.load(open(cfg_path, encoding="utf8")) if os.path.exists(cfg_path) else {}
    return {
        "model": "large-v3-turbo (CTranslate2 float32, CPU)",
        "mel": {
            "config": {"nFft": 400, "hop": 160, "window": "hann(periodic)", "center": True, "padMode": "reflect", "dropLastFrame": True, "nMels": 128, "melScale": "slaney (librosa htk=False, norm=slaney)", "log": "log10(max(x,1e-10)); max(x, max-8); (x+4)/4"},
            "window0": {"note": "samples [0, 480000) of speech_a, zero-padded to 30 s; max taken over the window", "stats": stats(mel), **frames(mel, 30)},
            "fullClip": {"note": "the whole clip plus 160 zero samples (faster-whisper's transcribe input); max taken over the clip", "frames": int(mel_full.shape[0]), "stats": stats(mel_full), **frames(mel_full, 300)},
        },
        "language": {"detected": lang, "p": r(lang_p, 4), "top": [[l, r(p, 4)] for l, p in all_p[:5]]},
        "options": {k: v for k, v in opts.items()},
        "tokens": {"sot": tok.sot, "eot": tok.eot, "en": tok.language, "transcribe": tok.transcribe, "noTimestamps": tok.no_timestamps, "timestampBegin": tok.timestamp_begin, "sotPrev": tok.sot_prev, "sotSequence": list(tok.sot_sequence), "textIds": tok.encode(" " + text)},
        "alignmentHeads": cfg.get("alignment_heads"),
        "suppressTokens": cfg.get("suppress_ids"),
        "suppressBegin": cfg.get("suppress_ids_begin"),
        "duration": r(info.duration),
        "text": text,
        "segments": segs,
    }


# -- MMS forced aligner (torchaudio MMS_FA) ----------------------------------------------------


LATIN = set("abcdefghijklmnopqrstuvwxyz'")


def mms_section(args, a, transcript):
    import unicodedata

    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle

    from torchaudio.pipelines._wav2vec2 import utils as w2v_utils

    model = w2v_utils._get_model(bundle._model_type, bundle._params)
    state = torch.load(args.mms, map_location="cpu")
    for key in ["aux.weight", "aux.bias"]:
        t = state[key]
        keep = [i for i in range(t.shape[0]) if i not in bundle._remove_aux_axis]
        state[key] = t[keep]
    model.load_state_dict(state)
    model = w2v_utils._extend_model(model, normalize_waveform=bundle._normalize_waveform, apply_log_softmax=True, append_star=False).eval()

    def normalise(word):
        w = word.lower().replace("’", "'")
        base = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
        return "".join(c for c in base if c in LATIN)

    words = transcript.split()
    norm = [normalise(w) for w in words]
    with torch.inference_mode():
        emission, _ = model(torch.from_numpy(a).unsqueeze(0))
    em = emission[0]
    labels = bundle.get_labels(star=None)
    dictionary = bundle.get_dict(star=None)
    tokens = [[dictionary[c] for c in w] for w in norm]
    flat = [t for w in tokens for t in w]
    aligned, scores = torchaudio.functional.forced_align(em.unsqueeze(0), torch.tensor([flat], dtype=torch.int32), blank=0)
    aligned, scores = aligned[0], scores[0].exp()
    spans = torchaudio.functional.merge_tokens(aligned, scores)
    ratio = len(a) / em.shape[0] / RATE
    out_words, k = [], 0
    for w, n, t in zip(words, norm, tokens):
        sp = spans[k : k + len(t)]
        k += len(t)
        out_words.append({
            "word": w, "norm": n, "tokens": t,
            "spans": [[s.start, s.end, r(s.score, 5)] for s in sp],
            "start": r(sp[0].start * ratio), "end": r(sp[-1].end * ratio), "conf": r(sum(s.score for s in sp) / len(sp), 5),
        })
    argmax = em.argmax(dim=-1).tolist()
    em_np = em.numpy()
    return {
        "model": {"file": os.path.basename(args.mms), "sha256": sha256(args.mms), "size": os.path.getsize(args.mms), "url": bundle._path},
        "params": bundle._params,
        "removeAuxAxis": list(bundle._remove_aux_axis),
        "normalizeWaveform": bundle._normalize_waveform,
        "sampleRate": bundle.sample_rate,
        "labels": list(labels),
        "frames": int(em.shape[0]),
        "secondsPerFrame": r(ratio, 9),
        "emission": {"note": "log-softmax over the 28 labels (no star)", "stats": stats(em_np), "argmax": "".join(labels[i] for i in argmax), **frames(em_np, 50)},
        "alignment": {"note": "torchaudio forced_align over the whole clip; spans are [start, end) frames with the mean probability; seconds = frame * secondsPerFrame", "path": "".join(labels[i] for i in aligned.tolist()), "words": out_words},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--librispeech", required=True)
    p.add_argument("--librivox", required=True)
    p.add_argument("--ecapa", required=True)
    p.add_argument("--whisper", required=True)
    p.add_argument("--mms", required=True)
    args = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    meta = build_fixtures(args)
    a = read_wav(os.path.join(HERE, "speech_a.wav"))
    b = read_wav(os.path.join(HERE, "speech_b.wav"))
    import faster_whisper
    import speechbrain
    import torchaudio

    out = {
        "generator": "make_parity.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "torchaudio": torchaudio.__version__, "speechbrain": speechbrain.__version__, "fasterWhisper": faster_whisper.__version__, "numpy": np.__version__},
        "fixtures": {
            "speech_a.wav": {"samples": len(a), "sha256": sha256(os.path.join(HERE, "speech_a.wav")), **meta["speech_a"]},
            "speech_b.wav": {"samples": len(b), "sha256": sha256(os.path.join(HERE, "speech_b.wav")), "source": "LibriVox heat_doolittle_ac_64kb.mp3", "span": list(B_SPAN)},
            "rate": RATE,
            "sampleSums": {"a": r(float(np.sum(a, dtype=np.float64)), 12), "b": r(float(np.sum(b, dtype=np.float64)), 12)},
        },
    }
    print("ECAPA…", flush=True)
    out["ecapa"] = ecapa_section(args, a, b)
    print("Whisper…", flush=True)
    out["whisper"] = whisper_section(args, a)
    print("MMS…", flush=True)
    out["mms"] = mms_section(args, a, meta["speech_a"]["text"])
    with open(os.path.join(HERE, "parity.json"), "w", encoding="utf8", newline="\n") as f:
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write("\n")
    print("wrote parity.json", os.path.getsize(os.path.join(HERE, "parity.json")), "bytes")


if __name__ == "__main__":
    main()
