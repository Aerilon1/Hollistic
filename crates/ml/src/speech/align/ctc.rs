//! CTC forced alignment: the Viterbi path of a known label sequence through per-frame
//! log-probabilities, and the token spans read from it. Ports of torchaudio's
//! `functional.forced_align` (CPU kernel: the same recursion, tie-breaking and end state) and
//! `functional.merge_tokens`.

/// One aligned token: frames `[start, end)` and the mean probability of its frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub token: usize,
    pub start: usize,
    pub end: usize,
    pub score: f32,
}

/// Largest trellis (frames × states) aligned at once: the back-pointers take one byte per cell.
pub const MAX_CELLS: usize = 400_000_000;

/// The best path of `targets` (label ids, no blanks) through `emission` (`frames × labels`
/// log-probabilities, row-major) with `blank` between and around them: one label per frame,
/// and that frame's log-probability. `None` when the labels can't fit in the frames (each
/// label needs a frame, repeats a blank between them), the trellis would exceed [`MAX_CELLS`],
/// or no path has a finite score.
pub fn forced_align(emission: &[f32], labels: usize, targets: &[usize], blank: usize) -> Option<(Vec<usize>, Vec<f32>)> {
    if labels == 0 || targets.is_empty() || targets.iter().any(|&t| t >= labels || t == blank) || blank >= labels {
        return None;
    }
    let frames = emission.len() / labels;
    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if frames < targets.len() + repeats {
        return None;
    }
    let s = 2 * targets.len() + 1;
    if frames.checked_mul(s)? > MAX_CELLS {
        return None;
    }
    let row = |t: usize| emission.get(t * labels..(t + 1) * labels);
    let label = |i: usize| if i.is_multiple_of(2) { blank } else { targets.get(i / 2).copied().unwrap_or(blank) };
    let neg = f32::NEG_INFINITY;
    let mut prev = vec![neg; s];
    let mut cur = vec![neg; s];
    let mut back = vec![0u8; frames * s];
    let r0 = row(0)?;
    prev[0] = r0[blank];
    prev[1] = r0[targets[0]];
    for t in 1..frames {
        let r = row(t)?;
        cur.fill(neg);
        let end = (2 * t + 2).min(s);
        for i in 0..end {
            let x0 = prev[i];
            let x1 = if i > 0 { prev[i - 1] } else { neg };
            let x2 = if i % 2 == 1 && i != 1 && targets[i / 2] != targets[i / 2 - 1] { prev[i - 2] } else { neg };
            // torchaudio's order: a strictly larger skip, then a strictly larger step, else stay.
            let (best, b) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            cur[i] = best + r[label(i)];
            back[t * s + i] = b;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut state = if prev[s - 1] > prev[s - 2] { s - 1 } else { s - 2 };
    if !prev[state].is_finite() {
        return None;
    }
    let mut path = vec![blank; frames];
    let mut scores = vec![0f32; frames];
    for t in (0..frames).rev() {
        let l = label(state);
        path[t] = l;
        scores[t] = row(t)?[l];
        state = state.checked_sub(usize::from(back[t * s + state]))?;
    }
    Some((path, scores))
}

/// The runs of equal labels in `path` that aren't `blank`, with the mean of `probs` (per-frame
/// probabilities, not logs) over each.
pub fn merge_tokens(path: &[usize], probs: &[f32], blank: usize) -> Vec<Span> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=path.len() {
        if i == path.len() || path[i] != path[start] {
            let token = path[start];
            if token != blank {
                let p = probs.get(start..i).unwrap_or(&[]);
                let score = if p.is_empty() { 0.0 } else { p.iter().sum::<f32>() / p.len() as f32 };
                out.push(Span { token, start, end: i, score });
            }
            start = i;
        }
    }
    out
}
