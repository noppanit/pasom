"""Splitting songs into drums, bass, vocals and the rest, and mixing two songs stem by stem."""
import logging

import numpy as np

from .audio import SR
from .models import separator

log = logging.getLogger("pasom")

STEMS = ("drums", "bass", "other", "vocals")
CONTEXT = 2.0           # extra seconds either side, so the model hears what surrounds the edges
SWITCH = int(0.05 * SR)


def separate(x, start, seconds):
    """Stems of x around [start, start + seconds], as (audio of shape (4 stems * channels, n), its start time).

    Adding the stems up gives back x exactly. None if the model is unavailable.
    """
    model = separator()
    if model is None:
        return None
    import torch
    first = max(0, int((start - CONTEXT) * SR))
    part = x[:, first:int((start + seconds + CONTEXT) * SR)]
    try:
        _, found = model.separate_tensor(torch.from_numpy(np.ascontiguousarray(part)), SR)
    except RuntimeError as e:                       # out of GPU memory, for example
        log.warning("Separating stems failed, using EQ for this transition (%s)", e)
        return None
    stems = np.stack([found[k].cpu().numpy() for k in STEMS]).astype(np.float32)
    stems[STEMS.index("other")] += part - stems.sum(0)
    return stems.reshape(-1, part.shape[1]), first / SR


def loudness(x, window):
    """RMS of x (channels, n) in a window centred on every 10 ms step."""
    step = SR // 100
    total = np.cumsum(np.pad((x.astype(np.float64) ** 2).mean(0), (window // 2 + 1, window // 2)))
    at = np.arange(0, x.shape[1], step)
    return np.sqrt(np.maximum(0, total[at + window] - total[at]) / window)


def pick_vocal_switch(vocals_a, vocals_b, candidates):
    """Of the candidate samples, the one that cuts into the fewest sung notes of either song."""
    window = int(0.4 * SR)
    a, b = loudness(vocals_a, window), loudness(vocals_b, window)
    a, b = a / (a.max() + 1e-3), b / (b.max() + 1e-3)
    step, middle = SR // 100, np.mean(candidates)
    return int(min(candidates, key=lambda i: a[min(i // step, len(a) - 1)] + b[min(i // step, len(b) - 1)]
                   + 0.3 * abs(i - middle) / middle))


def mix_stems(a, b, mid, switch, swap_rhythm=True):
    """Mix two (stems * channels, n) overlaps.

    Drums and bass swap at sample `mid`. Only a's vocals are heard before `switch`, and only b's after it.
    """
    n = a.shape[1]
    i = np.arange(n, dtype=np.float32)
    rise = np.sin(np.clip(i / mid, 0, 1) * np.pi / 2)
    fall = np.cos(np.clip((i - mid) / (n - mid), 0, 1) * np.pi / 2)
    if swap_rhythm:
        # b's first drum hit must be whole, so the swap finishes on the downbeat.
        rhythm = np.clip((i - mid) / (0.02 * SR) + 1, 0, 1)
        rhythm_a, rhythm_b = np.sqrt(1 - rhythm), np.sqrt(rhythm)
    else:
        rhythm_a, rhythm_b = np.cos(i / n * np.pi / 2), np.sin(i / n * np.pi / 2)
    gains_a = {"drums": rhythm_a, "bass": rhythm_a, "other": fall, "vocals": np.clip((switch - i) / SWITCH, 0, 1)}
    gains_b = {"drums": rhythm_b, "bass": rhythm_b, "other": rise, "vocals": np.clip((i - switch) / SWITCH, 0, 1)}
    channels = a.shape[0] // len(STEMS)
    out = np.zeros((channels, n), np.float32)
    for k, name in enumerate(STEMS):
        s = slice(k * channels, (k + 1) * channels)
        out += a[s] * gains_a[name] + b[s] * gains_b[name]
    return out


def vocals(x):
    return x[-(x.shape[0] // len(STEMS)):]


def without_vocals(x):
    return x[:-(x.shape[0] // len(STEMS))].reshape(len(STEMS) - 1, -1, x.shape[1]).sum(0)
