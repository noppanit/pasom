"""Songs with exactly known beats, so tests can measure real alignment error."""
import numpy as np

SR = 44100

# bpm, key root, minor, bars, seconds before the first downbeat
SPECS = {
    "house": (124, 9, True, 64, 0.7),
    "deep": (126.5, 4, True, 64, 1.9),
    "tech": (129, 9, True, 64, 0.2),
    "half": (63, 0, False, 32, 1.0),
    "slow": (95, 2, False, 40, 0.5),
}


def song(bpm, root, minor, bars, lead, seed=0):
    """Kick on every beat, snare on 2 and 4, off-beat hats, chords and bass in the middle."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    n = int((lead + bars * 4 * beat + 2) * SR)
    x = np.zeros(n)

    def add(t, s, g):
        i = int(t * SR)
        s = s[:max(0, n - i)]
        x[i:i + len(s)] += g * s

    def secs(d):
        return np.arange(int(d * SR)) / SR

    kick = np.sin(2 * np.pi * (50 * secs(.25) + 8 * (1 - np.exp(-secs(.25) * 30)))) * np.exp(-secs(.25) * 14)
    hat = rng.standard_normal(int(.05 * SR)) * np.exp(-secs(.05) * 90)
    snare = rng.standard_normal(int(.15 * SR)) * np.exp(-secs(.15) * 25)
    prog = [0, 8, 3, 10] if minor else [0, 7, 9, 5]
    for b in range(bars * 4):
        t, bar = lead + b * beat, b // 4
        add(t, kick, .9)
        if b % 4 in (1, 3):
            add(t, snare, .3)
        add(t + beat / 2, hat, .25)
        full = 8 <= bar < bars - 8
        deg = prog[bar % 4]
        third = 3 if (minor and deg == 0) else 4
        if b % 4 == 0 and (full or bar % 8 >= 4):
            tt = secs(4 * beat)
            e = np.exp(-tt * .5)
            for iv in (0, third, 7):
                f = 261.6 * 2 ** ((root + deg + iv) / 12 - (1 if root + deg + iv > 11 else 0))
                add(t, np.sin(2 * np.pi * f * tt) * e, .1)
        if full:
            add(t, np.sin(2 * np.pi * 65.4 * 2 ** (((root + deg) % 12) / 12) * secs(beat * .9)), .25)
    return (x / np.abs(x).max() * .8).astype(np.float32)


def onsets(y, approx):
    """Milliseconds between each expected time and the attack actually heard there."""
    from scipy.signal import butter, sosfiltfilt
    band = sosfiltfilt(butter(2, [2000, 9000], "band", fs=SR, output="sos"), y)
    e = np.convolve(np.abs(band), np.ones(60) / 60, "same")
    out = []
    for c in approx:
        i = int(c * SR)
        w = e[i - 4000:i + 4500]
        out.append((np.argmax(w > .4 * w.max()) - 4000) / SR * 1000)
    return np.array(out)


def quietest(y, window):
    """Lowest RMS level over any stretch of `window` samples; y is (samples, channels)."""
    total = np.cumsum(np.pad((y.astype(np.float64) ** 2).mean(1), (1, 0)))
    return float(np.sqrt(max(0, (total[window:] - total[:-window]).min()) / window))
