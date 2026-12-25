# Cutout bench

`effectcraft-cli cutout-bench` compares Remove Background with Roto Brush 2.0, 3.0 and 4.0
and with Object Matte on your own clips. Each clip needs hand-made ground-truth mattes. The bench
writes a JSON report and a Markdown table, and it checks the acceptance rule below. It never downloads anything.

## Running it

```
effectcraft-cli cutout-bench run
effectcraft-cli cutout-bench run --data D:\bench\cutout --methods roto3,autocutout --out results
```

- `--data DIR`: the data folder. Without it the bench reads `<modelsDir>\bench\cutout\`
  (`modelsDir` comes from `runtime.json`).
- `--methods m1,m2,…`: the methods to run (default: all). The choices are `roto2`, `roto3` and
  `roto4` (Roto Brush 2.0 / 3.0 / 4.0, where 4.0 is the Remove Background engine), `objectmatte`
  (Object Matte: one point, then one box) and `autocutout`.
- `--out DIR` (default: the working folder): writes `cutout-bench.json` and `cutout-bench.md`.

Every method runs in a fresh headless session with the ML worker, the same way the app runs it.
Roto Brush 2.0 / 3.0 and Object Matte use the trained model chosen with `roto.model.select` (the
report names it); with `classical` chosen they run on the classic engine, as in the app.
Run the bench when the GPU is idle and nothing else is using the worker.

## The data

One folder per clip under the data folder:

```
<data>\clip01\
    00000.png  00001.png  …      the frames (PNG or JPEG, in name order)
    gt\00000.png  gt\00012.png …  ground-truth mattes for about 10 frames
    clip.json                     {"kind": "animation" | "live", "fps": 24}
```

- A ground-truth file is named by the frame's index, counted from 0 in name order (five digits).
  It must be the same size as the frames. White marks the object (or opaque, if the PNG has
  transparency), and everything else is background. Mark one object per clip: everything you
  would cut out together.
- To make the mattes, cut the object out by hand in any paint program, or with Hollistic's own
  tools followed by careful manual fixes. Spread the ~10 frames over the shot, and include the
  hard ones (fast motion, occlusion, hair, cuts).
- Use four clips: two live action and two animation.

## What it measures

The scripted user (`cutout_bench/policy.rs`) repeats one step. It scores every ground-truth frame,
takes the worst one and clicks the centre (the deepest point) of its largest error region: a
positive click on missed foreground, a negative one on kept background. For Roto Brush the click
becomes a short foreground or background stroke. After each action the method propagates. The run
stops when the clip's mean J&F reaches 0.95, when the method takes no more prompts (Object Matte
takes a point and a box), or after 20 actions.

- **J** is the IoU and **F** the boundary F-measure. Boundaries count as matched within 0.8 % of
  the frame diagonal, as in the DAVIS benchmark. J&F is their mean (`track/src/cutout/score.rs`).
  The masks are read from a render of the layer's alpha, cut at 50 %.
- **J&F@k** is the mean J&F after k actions; a run that stopped earlier keeps its last value.
  **J&F (area)** is the mean of J&F@1 … J&F@20, which compares methods at equal clicks.
- **actions to 0.95**, **seconds** (the compute for all actions, including reading the masks back)
  and **seconds to 0.95** (the time to finish).

## Acceptance

The rule passes when, on every clip, Remove Background beats Roto Brush 2.0 and 3.0 both on J&F at equal
clicks (the area) and on time to finish (reaching 0.95 beats never reaching it). Remove Background must
also beat Object Matte on J&F at equal clicks on at least three clips. The rule isn't judged when
one of those methods wasn't run or failed on a clip. The Markdown report lists each comparison.
