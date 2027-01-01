"""End to end: analyze, plan and render synthetic songs, then measure the result."""
import json

import numpy as np
import soundfile as sf
from synth import SPECS, quietest


def test_bad_files_are_skipped(mix):
    titles = {s["title"] for s in json.loads(mix.plan_file.read_text(encoding="utf-8"))["songs"]}
    assert titles == {*SPECS, "ambient"}


def test_planned_blends_land_on_the_true_beats(mix):
    plan = json.loads(mix.plan_file.read_text(encoding="utf-8"))
    blends = 0
    for a, b, t in zip(plan["songs"], plan["songs"][1:], plan["transitions"]):
        if t["style"] != "blend":
            continue
        blends += 1
        pa, pb = (60 / SPECS[s["title"]][0] for s in (a, b))
        la, lb = SPECS[a["title"]][4], SPECS[b["title"]][4]
        for frac in (0, .5, 1):
            ta = t["a_out"] + frac * t["seconds"]
            tb = t["b_in"] + frac * t["seconds"] * t["speed"]
            ea = ((ta - la) / pa + .5) % 1 - .5
            eb = ((tb - lb) / pb + .5) % 1 - .5
            assert abs(ea * pa - eb * pb / t["speed"]) < .010
    assert blends >= 2


def test_mix_has_no_gaps_and_no_clipping(mix):
    y, sr = sf.read(mix.out)
    assert not np.isnan(y).any() and np.abs(y).max() < 1
    assert quietest(y[sr:-4 * sr], sr // 2) > .005
