import json

import numpy as np
import pytest
from synth import SR, onsets, song

from pasom.ratings import rate
from pasom.render import entry


@pytest.mark.parametrize("speed", [0.94, 1.03, 1.07])
def test_stretch_keeps_time(speed):
    beat = 60 / 124
    x = np.stack([song(124, bars=40, lead=0.7)] * 2).astype(np.float32)
    y, _ = entry(x, {"seconds": 64 * beat / speed, "speed": speed, "b_in": 0.7}, beat)
    k = np.arange(1, 95) + 0.5
    edges = [0, 64 * beat] + [(64 + 8 * j) * beat for j in range(1, 5)]
    speeds = [speed] + [speed + (1 - speed) * j / 5 for j in range(1, 5)]
    lengths = [(b - a) / s for a, b, s in zip(edges, edges[1:], speeds, strict=False)]
    where = np.interp(k * beat, edges, np.cumsum([0] + lengths))
    error = onsets(y[0], where) - onsets(x[0], 0.7 + k * beat)
    assert np.abs(error).max() < 0.005
    assert SR == 44100


def test_rating_flow(mix, tmp_path):
    out = tmp_path / "ratings.jsonl"
    answers = iter(["nine", "4 smooth", "", "2 vocals clash", "q"])
    rate(mix["out"].with_suffix(".plan.json"), out, ask=lambda _: next(answers))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["score"] for r in rows] == [4, 2]
    assert rows[1]["note"] == "vocals clash" and "key_distance" in rows[0]
