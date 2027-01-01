import json

import numpy as np
import soundfile as sf
from conftest import SPECS, pasom
from synth import beat_error


def test_bad_files_are_skipped(mix):
    titles = {s["title"] for s in mix["plan"]["songs"]}
    assert titles == set(SPECS) | {"ambient"}
    assert mix["log"].stderr.count("skipped") == 3


def test_blends_line_up_on_real_beats(mix):
    plan, blends = mix["plan"], 0
    for a, b, t in zip(plan["songs"], plan["songs"][1:], plan["transitions"], strict=False):
        if t["style"] == "fade":
            continue
        blends += 1
        (bpm_a, *_, lead_a), (bpm_b, *_, lead_b) = SPECS[a["title"]], SPECS[b["title"]]
        # Both songs leave and enter on a true downbeat.
        assert abs(beat_error(t["a_out"], bpm_a, lead_a, 4 if bpm_a > 70 else 2)) < 0.02
        assert abs(beat_error(t["b_in"], bpm_b, lead_b, 4 if bpm_b > 70 else 2)) < 0.02
    assert blends >= 2


def test_audio_is_clean(mix):
    y, sr = sf.read(mix["out"])
    assert sr == 44100 and not np.isnan(y).any() and np.abs(y).max() <= 1
    level = np.sqrt(np.convolve((y**2).mean(1), np.ones(sr // 2) / (sr // 2), "same"))
    assert level[sr : -4 * sr].min() > 0.01  # no holes at the transitions


def test_edited_plan_renders(mix, tmp_path):
    plan = json.loads(json.dumps(mix["plan"]))
    plan["songs"], plan["transitions"] = plan["songs"][-2:], plan["transitions"][-1:]
    f = tmp_path / "edit.json"
    f.write_text(json.dumps(plan))
    assert pasom("--plan", f, "-o", tmp_path / "e.m4a").returncode == 0
    plan["transitions"][0]["a_out"] = 9999
    f.write_text(json.dumps(plan))
    r = pasom("--plan", f, "-o", tmp_path / "e.m4a")
    assert r.returncode != 0 and "runs out of audio" in r.stderr


def test_friendly_errors(tmp_path):
    assert "at least 2" in pasom(tmp_path).stderr
    assert "Plan not found" in pasom("--rate", tmp_path / "nope.json").stderr
