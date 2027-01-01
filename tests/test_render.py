import numpy as np
import pytest
from synth import SPECS, SR, onsets, quietest, song

from pasom.planning import ramp
from pasom.render import edges, transition, warp


def blend(a, b, bars, b_beats_per_beat=1.0):
    """A perfect plan for two synthetic songs, entering b at its first downbeat."""
    pa, pb = 60 / SPECS[a][0], 60 / SPECS[b][0]
    t = {"style": "blend", "bars": bars, "a_out": SPECS[a][4] + 64 * pa, "b_in": SPECS[b][4],
         "a_bar": 4 * pa, "b_bar": 4 * pb * b_beats_per_beat}
    return t | {"seconds": float(ramp(t).sum())}


@pytest.mark.parametrize("a, b, bars, half_time", [
    ("slow", "tech", 16, 1.0),      # 95 to 129 BPM: 36%, past the largest gap Pasom blends
    ("tech", "deep", 8, 1.0),
    ("house", "half", 8, 0.5),      # 124 to 63 BPM, counted as 126
])
def test_both_songs_stay_on_the_beat_through_a_tempo_ramp(a, b, bars, half_time):
    t = blend(a, b, bars, half_time)
    lines = edges(t)
    heard = []
    for name, start, bar in ((a, t["a_out"], t["a_bar"]), (b, t["b_in"], t["b_bar"])):
        x = song(*SPECS[name])[None]
        y = warp(x, start, bar, lines)
        assert y.shape[1] == lines[-1]
        # Every off-beat hat that falls inside the overlap, in song time and then in mix time.
        beat = 60 / SPECS[name][0]
        src = start + (np.arange(int(bars * bar / beat)) + .5) * beat
        want = np.interp((src - start) / bar, np.arange(bars + 1), lines / SR)
        inside = (want > .15) & (want < lines[-1] / SR - .15)
        err = onsets(y[0], want[inside]) - onsets(x[0], src[inside])
        heard.append(err)
    assert max(abs(e).max() for e in heard) < 6         # milliseconds


def test_tempo_ramp_goes_from_one_tempo_to_the_other_in_small_steps():
    t = blend("slow", "tech", 16)
    bars = ramp(t)
    assert bars[0] == pytest.approx(t["a_bar"]) and bars[-1] == pytest.approx(t["b_bar"])
    assert abs(np.diff(np.log(bars))).max() < .03


def test_echo_out_fades_without_a_hole():
    beat = 60 / SPECS["slow"][0]
    t = {"style": "echo", "a_out": SPECS["slow"][4] + 64 * beat, "b_in": SPECS["tech"][4], "beat": beat,
         "seconds": 8 * beat}
    a, b = (np.tile(song(*SPECS[n]), (2, 1)) for n in ("slow", "tech"))
    y = transition(a, b, t)
    levels = [np.sqrt((y[:, int(k * beat * SR):int((k + 1) * beat * SR)] ** 2).mean()) for k in range(4)]
    assert levels == sorted(levels, reverse=True)       # each repeat is quieter
    assert quietest(y.T, SR // 2) > .01
