import logging

import numpy as np
import pytest
from synth import SPECS, SR, song

from pasom import analysis, models
from pasom.analysis import vote_downbeats


def test_downbeat_vote_survives_a_few_wrong_ones():
    assert vote_downbeats(np.array([2, 6, 10.1, 13, 18, 22])) == (4, 2)


def test_waltz_is_not_treated_as_four_four():
    assert vote_downbeats(np.arange(1, 60, 3)) == (3, 1)


def test_missing_model_warns_and_falls_back(caplog):
    models.beat_model.cache_clear()
    with caplog.at_level(logging.WARNING, logger="pasom"):
        assert models.beat_model() is None
    assert "librosa" in caplog.text


@pytest.mark.models
@pytest.mark.parametrize("name", ["slow", "house"])
def test_beat_this_finds_the_true_grid(name, tmp_path, monkeypatch):
    import soundfile as sf
    monkeypatch.delenv("PASOM_NO_MODELS")
    models.beat_model.cache_clear()
    sf.write(tmp_path / "s.wav", song(*SPECS[name]), SR)
    s = analysis.analyze(tmp_path / "s.wav")
    models.beat_model.cache_clear()
    beat, lead = 60 / SPECS[name][0], SPECS[name][4]
    for g in (s["grid_in"], s["grid_out"]):
        assert abs(g["period"] - beat) < .0005
        bars = (g["t0"] - lead) / (4 * beat)
        assert abs(bars - round(bars)) * 4 * beat < .015     # right beat and right beat of the bar
