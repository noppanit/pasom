"""End to end: analyze, plan and render synthetic songs, then measure the result."""
import json

import numpy as np
import soundfile as sf
from synth import SPECS, quietest

from pasom.planning import ramp


def test_bad_files_are_skipped(mix):
    titles = {s["title"] for s in json.loads(mix.plan_file.read_text(encoding="utf-8"))["songs"]}
    assert titles == {*SPECS, "ambient"}


def test_planned_transitions_land_on_the_true_beats(mix):
    plan = json.loads(mix.plan_file.read_text(encoding="utf-8"))
    styles = []
    for a, b, t in zip(plan["songs"], plan["songs"][1:], plan["transitions"]):
        styles.append(t["style"])
        if t["style"] == "fade":
            continue
        pa, pb = (60 / SPECS[s["title"]][0] for s in (a, b))
        la, lb = SPECS[a["title"]][4], SPECS[b["title"]][4]
        assert abs(t["b_in"] - lb - round((t["b_in"] - lb) / pb) * pb) < .030       # librosa reads ~20 ms late
        if t["style"] == "echo":
            continue
        mix_bar = ramp(t)
        for k in range(t["bars"]):                      # distance from the true beat, at mix speed
            ta, tb = t["a_out"] + k * t["a_bar"], t["b_in"] + k * t["b_bar"]
            ea = ((ta - la) / pa + .5) % 1 - .5
            eb = ((tb - lb) / pb + .5) % 1 - .5
            assert abs(ea * pa * mix_bar[k] / t["a_bar"] - eb * pb * mix_bar[k] / t["b_bar"]) < .015
    assert styles.count("blend") >= 3


def test_mix_has_no_gaps_and_no_clipping(mix):
    y, sr = sf.read(mix.out)
    assert not np.isnan(y).any() and np.abs(y).max() < 1
    assert quietest(y[sr:-4 * sr], sr // 2) > .005
