"""Measure a finished mix: beat alignment in every blend, silence gaps and clipping.

    uv run python tools/check_mix.py mix.plan.json mix.mp3

Each song is warped on its own and Beat This! listens to it, so the check does
not trust the beat grid the plan was made from.
"""
import json
import sys
from pathlib import Path

import numpy as np

from pasom.audio import SR, decode
from pasom.models import beat_model
from pasom.render import edges, warp


def beats_of(song, start, bar, lines):
    x = decode(song["path"], SR, 2)
    return beat_model()(warp(x, start, bar, lines).mean(0), SR)[0]


def main(plan_file, mix_file):
    plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    for a, b, t in zip(plan["songs"], plan["songs"][1:], plan["transitions"]):
        name = f"{a['title']} -> {b['title']}"
        if t["style"] != "blend":
            print(f"{name}: {t['style']}")
            continue
        lines = edges(t)
        ba = beats_of(a, t["a_out"], t["a_bar"], lines)
        bb = beats_of(b, t["b_in"], t["b_bar"], lines)
        if not len(ba) or not len(bb):
            print(f"{name}: no beats heard")
            continue
        few, many = sorted((ba, bb), key=len)       # half time: compare the beats both have
        off = np.array([many[np.abs(many - x).argmin()] - x for x in few]) * 1000
        print(f"{name}: {len(few)} shared beats, median {np.median(np.abs(off)):.0f} ms apart, "
              f"90% within {np.percentile(np.abs(off), 90):.0f} ms")
    y = decode(mix_file, SR, 2)
    total = np.cumsum(np.pad((y.astype(np.float64) ** 2).mean(0), (1, 0)))
    w = SR // 2
    rms = np.sqrt(np.maximum(0, total[w:] - total[:-w]) / w)[SR:-5 * SR]
    print(f"quietest half second {20 * np.log10(rms.min() + 1e-9):.0f} dB at {(rms.argmin() + SR) / SR:.0f} s, "
          f"peak {np.abs(y).max():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
