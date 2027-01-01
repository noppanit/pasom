"""Songs with known beats, so tests can measure alignment instead of guessing."""

import numpy as np

SR = 44100


def song(bpm, root=9, minor=True, bars=48, lead=0.5, seed=0):
    """Four-on-the-floor with an 8-bar drum intro and outro. Beat n is at lead + n * 60 / bpm."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    n = int((lead + bars * 4 * beat + 2) * SR)
    x = np.zeros(n)

    def add(t, s, g):
        i = int(t * SR)
        s = s[: max(0, n - i)]
        x[i : i + len(s)] += g * s

    def times(d):
        return np.arange(int(d * SR)) / SR

    t = times(0.25)
    kick = np.sin(2 * np.pi * (50 * t + 8 * (1 - np.exp(-t * 30)))) * np.exp(-t * 14)
    hat = rng.standard_normal(int(0.05 * SR)) * np.exp(-times(0.05) * 90)
    snare = rng.standard_normal(int(0.15 * SR)) * np.exp(-times(0.15) * 25)
    chords = [0, 8, 3, 10] if minor else [0, 7, 9, 5]
    for b in range(bars * 4):
        at, bar = lead + b * beat, b // 4
        full = 8 <= bar < bars - 8
        add(at, kick, 0.9)
        add(at + beat / 2, hat, 0.25)
        if b % 4 in (1, 3):
            add(at, snare, 0.3)
        degree = chords[bar % 4]
        if b % 4 == 0 and (full or bar % 8 >= 4):
            tt = times(4 * beat)
            for iv in (0, 3 if (minor and degree == 0) else 4, 7):
                f = 261.6 * 2 ** (((root + degree + iv) % 12) / 12)
                add(at, np.sin(2 * np.pi * f * tt) * np.exp(-tt * 0.5), 0.1)
        if full:
            add(at, np.sin(2 * np.pi * 65.4 * 2 ** (((root + degree) % 12) / 12) * times(beat * 0.9)), 0.25)
    return x / np.abs(x).max() * 0.8


def beat_error(t, bpm, lead, unit=1):
    """Seconds from time t to the nearest multiple of `unit` beats."""
    period = unit * 60 / bpm
    return ((t - lead) / period + 0.5) % 1 * period - period / 2


def onsets(y, approx):
    """Where the hi-hats really land near each expected time, in seconds of error."""
    from scipy.signal import butter, sosfiltfilt

    band = sosfiltfilt(butter(2, [2000, 9000], "band", fs=SR, output="sos"), y)
    e = np.convolve(np.abs(band), np.ones(60) / 60, "same")
    out = []
    for c in approx:
        i = int(c * SR)
        w = e[i - 4000 : i + 4500]
        out.append((np.argmax(w > 0.4 * w.max()) - 4000) / SR)
    return np.array(out)
