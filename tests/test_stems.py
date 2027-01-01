import numpy as np
import pytest

from pasom import stems
from pasom.audio import SR
from pasom.stems import STEMS, mix_stems, pick_vocal_switch, separate

N = 4 * SR


def only(name, level=1.0):
    """An overlap in which one stem is a constant and the others are silent."""
    x = np.zeros((8, N), np.float32)
    k = STEMS.index(name)
    x[2 * k:2 * k + 2] = level
    return x


def test_two_voices_are_never_heard_together():
    silent = np.zeros((8, N), np.float32)
    a = mix_stems(only("vocals"), silent, N // 2, 90000)
    b = mix_stems(silent, only("vocals"), N // 2, 90000)
    assert not (a * b).any()
    assert a[0, 0] == 1 and b[0, -1] == 1


@pytest.mark.parametrize("name", ["drums", "bass"])
def test_rhythm_changes_hands_on_the_downbeat(name):
    silent = np.zeros((8, N), np.float32)
    mid = N // 2
    a = mix_stems(only(name), silent, mid, mid)[0]
    b = mix_stems(silent, only(name), mid, mid)[0]
    assert a[mid - SR // 20] == 1 and a[mid] == 0
    assert b[mid - SR // 20] == 0 and b[mid] == 1


def test_overlap_starts_as_song_a_and_ends_as_song_b():
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal((8, N)).astype(np.float32) for _ in range(2))
    y = mix_stems(a, b, N // 2, N // 2)
    assert np.allclose(y[:, 0], a[:, 0].reshape(4, 2).sum(0), atol=1e-5)
    assert np.allclose(y[:, -1], b[:, -1].reshape(4, 2).sum(0), atol=1e-3)


def test_voices_change_over_in_a_pause():
    t = np.arange(N) / SR
    sung = (np.sin(2 * np.pi * 300 * t) * .3).astype(np.float32)
    a, b = np.stack([sung * (t < 2.4)] * 2), np.stack([sung * (t > 3.1)] * 2)
    switch = pick_vocal_switch(a, b, list(range(SR, 4 * SR, SR // 4)))
    assert 2.4 < switch / SR < 3.1


def test_stems_add_up_to_the_song_even_if_the_model_loses_some(monkeypatch):
    class Lossy:
        def separate_tensor(self, x, sr):
            return x, {name: x * .2 for name in STEMS}

    class Torch:
        """Just enough of torch for separate(), which is not installed for the fast tests."""
        from_numpy = staticmethod(lambda x: Tensor(x))

    class Tensor(np.ndarray):
        def __new__(cls, x):
            return np.asarray(x).view(cls)

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    monkeypatch.setitem(__import__("sys").modules, "torch", Torch)
    monkeypatch.setattr(stems, "separator", Lossy)
    x = np.random.default_rng(0).standard_normal((2, 10 * SR)).astype(np.float32)
    found, start = separate(x, 4, 2)
    assert start == 2 and found.shape == (8, 6 * SR)
    assert np.allclose(found.reshape(4, 2, -1).sum(0), x[:, 2 * SR:8 * SR], atol=1e-5)


@pytest.mark.models
def test_htdemucs_tells_drums_from_bass(monkeypatch):
    from synth import SPECS, song

    from pasom import models
    monkeypatch.delenv("PASOM_NO_MODELS")
    models.separator.cache_clear()
    x = np.tile(song(*SPECS["slow"]), (2, 1))
    found, _ = separate(x, 30, 6)
    models.separator.cache_clear()
    level = np.sqrt((found.reshape(4, -1) ** 2).mean(1))
    assert level[STEMS.index("vocals")] < .1 * level[STEMS.index("drums")]
    assert level[STEMS.index("bass")] > .01
