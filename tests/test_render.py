import numpy as np
import pytest
from synth import onsets, song

from pasom.render import entry


@pytest.mark.parametrize("speed", [.94, 1.03, 1.07])
def test_stretching_keeps_beats_in_time(speed):
    beat = 60 / 124
    x = song(124, 9, True, 64, .7)
    x = np.stack([x, x])
    y, _ = entry(x, {"seconds": 64 * beat / speed, "speed": speed, "b_in": .7}, beat)
    # Where each off-beat hat should land: matched speed first, then four steps back to normal.
    k = np.arange(1, 95) + .5
    edges = [0, 64 * beat] + [64 * beat + 8 * beat * j for j in range(1, 5)]
    speeds = [speed] + [speed + (1 - speed) * j / 5 for j in range(1, 5)]
    lengths = [(b - a) / s for a, b, s in zip(edges, edges[1:], speeds)]
    expected = np.interp(k * beat, edges, np.cumsum([0] + lengths))
    assert abs(onsets(y[0], expected) - onsets(x[0], .7 + k * beat)).max() < 5
