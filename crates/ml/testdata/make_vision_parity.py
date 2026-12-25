"""reference outputs for the matte and detection parity tests
(`vision::tests_segment`).

Run with the AI runtime's Python (numpy, torch, onnxruntime; nothing else):

    <runtime>\\env\\Scripts\\python.exe -I make_vision_parity.py <frame weights folder>

The frames are the committed PNG fixtures (`segment/animation.png`, `detect/street.png`), read by the
small PNG reader below, scaled to 0..1 and rounded to float16 as the app sends them. The
preprocessing is the models' own: the frame letterboxed into the model's square with PyTorch's
bilinear resize (`align_corners=False`, no antialiasing: OpenCV's `INTER_LINEAR`), the border
zero (the matte model) or grey 114/255 (YOLO). ONNX Runtime runs on the CPU. Written next to
this script:

- `segment/isnet-anime.f32`: the matte at the frame's size (float32, row-major, every 3rd row
  and column), and `segment/meta.json` (sizes, model SHA-256, the IoU against the mask);
- `detect/reference.json`: per model the boxes after per-class non-maximum suppression
  (confidence 0.25, IoU 0.45, at most 100), in frame pixels.
"""

import hashlib
import json
import os
import struct
import sys
import zlib

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 3
CONF, IOU, MAX_DET = 0.25, 0.45, 100


def read_png(path):
    """8-bit grey, RGB or RGBA, non-interlaced PNG as an h x w x c uint8 array."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, w = 8, b"", None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and interlace == 0, (depth, interlace)
            c = {0: 1, 2: 3, 6: 4}[ctype]
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * c
    out = np.zeros((h, stride), np.int32)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = np.frombuffer(raw, np.uint8, stride, y * (stride + 1) + 1).astype(np.int32)
        cur = np.zeros(stride, np.int32)
        for i in range(stride):
            a = cur[i - c] if i >= c else 0
            b = prev[i]
            cc = prev[i - c] if i >= c else 0
            if f == 0:
                p = 0
            elif f == 1:
                p = a
            elif f == 2:
                p = b
            elif f == 3:
                p = (a + b) // 2
            else:
                pa, pb, pc = abs(b - cc), abs(a - cc), abs(a + b - 2 * cc)
                p = a if pa <= pb and pa <= pc else (b if pb <= pc else cc)
            cur[i] = (line[i] + p) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, c).astype(np.uint8)


def frame(path):
    """The frame as the app sends it: RGB 0..1 rounded to float16, back to float32."""
    px = read_png(path)[:, :, :3]
    return (px.astype(np.float32) / 255.0).astype(np.float16).astype(np.float32)


def rnd(v):
    return int(np.floor(v + 0.5))


def letterbox(img, side, fill):
    h, w, _ = img.shape
    k = min(side / w, side / h)
    nw, nh = min(max(rnd(w * k), 1), side), min(max(rnd(h * k), 1), side)
    px, py = (side - nw) // 2, (side - nh) // 2
    t = torch.from_numpy(np.clip(img, 0, 1)).permute(2, 0, 1)[None]
    r = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
    x = torch.full((1, 3, side, side), fill, dtype=torch.float32)
    x[:, :, py:py + nh, px:px + nw] = r
    return x.numpy(), (nw, nh, px, py)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def session(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def segment(weights):
    path = os.path.join(weights, "segment", "isnetis.onnx")
    img = frame(os.path.join(HERE, "segment", "animation.png"))
    h, w, _ = img.shape
    x, (nw, nh, px, py) = letterbox(img, 1024, 0.0)
    s = session(path)
    mask = s.run(None, {s.get_inputs()[0].name: x})[0][0, 0]
    crop = torch.from_numpy(np.ascontiguousarray(mask[py:py + nh, px:px + nw]))[None, None]
    m = F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy().clip(0, 1)
    m[::STEP, ::STEP].astype("<f4").tofile(os.path.join(HERE, "segment", "isnet-anime.f32"))
    truth = read_png(os.path.join(HERE, "segment", "animation_mask.png"))[:, :, 0] >= 128
    pred = m >= 0.5
    iou = float((truth & pred).sum() / max((truth | pred).sum(), 1))
    meta = {"width": w, "height": h, "step": STEP, "model": "isnet-anime-fp32", "sha256": sha(path), "iou": iou}
    json.dump(meta, open(os.path.join(HERE, "segment", "meta.json"), "w"), indent=1)
    print("segment: IoU", iou)


def box_iou(a, b):
    ix = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    iy = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    i = ix * iy
    area = lambda r: max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def detect(weights):
    img = frame(os.path.join(HERE, "detect", "street.png"))
    h, w, _ = img.shape
    x, (nw, nh, px, py) = letterbox(img, 640, 114.0 / 255.0)
    out = {"width": w, "height": h, "confidence": CONF, "iou": IOU, "models": {}}
    for name, file in [("yolov9-s", "yolov9s.onnx"), ("yolov9-m", "yolov9m.onnx"), ("yolov9-c", "yolov9c.onnx")]:
        path = os.path.join(weights, "detect", file)
        if not os.path.exists(path):
            print("skipping", name)
            continue
        s = session(path)
        o = s.run(None, {s.get_inputs()[0].name: x})[0][0]  # 84 x anchors
        scores = o[4:]
        cls = scores.argmax(0)
        best = scores.max(0)
        cand = []
        for i in np.nonzero(best >= CONF)[0]:
            cx, cy, bw, bh = (float(v) for v in o[:4, i])
            fx = lambda v: (v - px) * w / nw
            fy = lambda v: (v - py) * h / nh
            b = [min(max(fx(cx - bw / 2), 0), w), min(max(fy(cy - bh / 2), 0), h), min(max(fx(cx + bw / 2), 0), w), min(max(fy(cy + bh / 2), 0), h)]
            if b[2] > b[0] and b[3] > b[1]:
                cand.append({"class": int(cls[i]), "score": float(min(best[i], 1.0)), "bbox": b})
        cand.sort(key=lambda d: -d["score"])
        kept = []
        for d in cand:
            if len(kept) >= MAX_DET:
                break
            if any(k["class"] == d["class"] and box_iou(k["bbox"], d["bbox"]) > IOU for k in kept):
                continue
            kept.append(d)
        out["models"][name] = {"sha256": sha(path), "boxes": kept}
        print(name, [(d["class"], round(d["score"], 2)) for d in kept])
    json.dump(out, open(os.path.join(HERE, "detect", "reference.json"), "w"), indent=1)


if __name__ == "__main__":
    weights = sys.argv[1]
    segment(weights)
    detect(weights)
