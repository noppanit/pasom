"""Signals: tempo, beat grid, key, loudness and structure of one song."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .audio import ASR, decode
from .models import beat_model

HOP = 256
ANALYSIS_VERSION = 3
TARGET_LUFS = -14.0
MIN_SONG = 30.0


MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = "C C# D Eb E F F# G Ab A Bb B".split()


def detect_key(chroma):
    """Return (name, camelot number 1-12, 'A' minor / 'B' major)."""
    v = chroma.mean(axis=1)
    if v.std() < 1e-6:
        return "?", 0, "?"
    best = max(((np.corrcoef(np.roll(prof, k), v)[0, 1], k, mode)
                for k in range(12) for prof, mode in ((MAJOR, "B"), (MINOR, "A"))))
    _, k, mode = best
    relative_major = k if mode == "B" else (k + 3) % 12
    camelot = (relative_major * 7 + 7) % 12 + 1
    return NOTES[k] + ("" if mode == "B" else "m"), camelot, mode


def find_beats(y, env):
    """(beat times, downbeat times). Downbeats are None when only librosa is available."""
    model = beat_model()
    if model:
        beats, downbeats = model(y, ASR)
        return np.asarray(beats, float), np.asarray(downbeats, float)
    import librosa
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=ASR, hop_length=HOP, units="time", trim=False)
    return np.asarray(beats, float), None


def fit_grid(beats, downbeats, env, low_env, chroma, lo, hi):
    """Fit a straight beat grid to the beats in [lo, hi] seconds.

    Fitting locally (intro and outro separately) means slow drift over a song
    doesn't matter; only wobble inside the transition window does.
    """
    b = beats[(beats >= lo) & (beats <= hi)]
    if len(b) < 16:
        return None
    period = float(np.median(np.diff(b)))
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(b) / period)))])
    keep = np.ones(len(b), bool)
    for _ in range(3):
        period, t0 = np.polyfit(idx[keep], b[keep], 1)
        res = b - (t0 + period * idx)
        keep = np.abs(res) <= max(0.02, 2.5 * np.median(np.abs(res)))
        if keep.sum() < 12:
            return None
    jitter = float(np.sqrt(np.mean(res ** 2)))

    fps = ASR / HOP
    grid = t0 + period * np.arange(int(idx[-1]) + 1)
    frames = np.clip(np.round(grid * fps).astype(int), 0, len(env) - 1)

    def peak(e, f):
        return np.array([e[max(0, i - 2):i + 3].max() for i in f])

    a, z = int(lo * fps), max(int(lo * fps) + 1, int(hi * fps))
    pulse = float(peak(env, frames).mean() / (env[a:z].mean() + 1e-9))

    meter = 4
    if downbeats is not None:
        meter, phase = vote_downbeats((downbeats[(downbeats >= lo) & (downbeats <= hi)] - t0) / period)
    else:
        # Trackers often lock onto off-beat hi-hats. The kick tells us the real beat.
        off = np.clip(np.round((grid + period / 2) * fps).astype(int), 0, len(env) - 1)
        if peak(low_env, off).mean() > 1.2 * peak(low_env, frames).mean():
            t0, frames = t0 + period / 2, off

        # Downbeat = beat phase with most kick/bass attack plus harmonic change.
        kick = peak(low_env, frames)
        half = max(1, int(period * fps))
        change = np.array([
            1 - np.dot(u := chroma[:, max(0, f - half):f + 1].mean(1), w := chroma[:, f:f + half].mean(1))
            / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9) for f in frames])
        score = kick / (kick.mean() + 1e-9) + 1.5 * change / (change.mean() + 1e-9)
        phase = int(np.argmax([score[p::4].mean() for p in range(4)]))
    return {"t0": float(t0 + phase * period), "period": float(period), "meter": meter,
            "jitter": jitter, "pulse": pulse}


def vote_downbeats(positions):
    """(beats per bar, which beat of the grid starts a bar) from downbeats given in beats."""
    k = np.round(positions).astype(int)
    if len(k) < 3:
        return 4, 0
    gaps = np.diff(k)
    meter = 3 if (gaps % 4 != 0).mean() > .5 and (gaps % 3 == 0).mean() > .5 else 4
    return meter, int(np.bincount(k % meter, minlength=meter).argmax())


def analyze(path):
    import librosa
    import pyloudnorm

    y = decode(path, ASR, 1)[0]
    dur = len(y) / ASR
    if dur < MIN_SONG:
        raise ValueError(f"only {dur:.0f}s long (minimum {MIN_SONG:.0f}s)")
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    if rms.max() < 1e-3:
        raise ValueError("file is silent")

    fps = ASR / HOP
    smooth = np.convolve(rms, np.ones(int(fps)) / int(fps), "same")
    active = np.flatnonzero(smooth > 0.12 * np.percentile(smooth, 90))
    start, end = active[0] / fps, min(dur, active[-1] / fps)

    mel = librosa.feature.melspectrogram(y=y, sr=ASR, hop_length=HOP, n_mels=96)
    db = librosa.power_to_db(mel, ref=np.max)
    env = librosa.onset.onset_strength(S=db, sr=ASR, hop_length=HOP)
    low_env = librosa.onset.onset_strength(S=db[:8], sr=ASR, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=y, sr=ASR, hop_length=HOP)
    n = min(len(env), chroma.shape[1])
    env, low_env, chroma = env[:n], low_env[:n], chroma[:, :n]
    beats, downbeats = find_beats(y, env)

    span = min(60.0, (end - start) / 2)
    grid_in = fit_grid(beats, downbeats, env, low_env, chroma, start, start + span)
    grid_out = fit_grid(beats, downbeats, env, low_env, chroma, end - span, end)
    period = float(np.median(np.diff(beats))) if len(beats) > 8 else 0.5

    # Section novelty, sampled every half second, to put mixes on section changes.
    feats = np.vstack([chroma, (db[:, :n] + 80) / 40])
    w, step = int(8 * fps), int(fps / 2)
    csum = np.cumsum(np.pad(feats, ((0, 0), (1, 0))), axis=1)
    nov = np.zeros(n // step + 1)
    for j in range(len(nov)):
        f = j * step
        if f - w >= 0 and f + w < n:
            nov[j] = np.linalg.norm((csum[:, f + w] - 2 * csum[:, f] + csum[:, f - w]) / w)
    nov /= nov.max() + 1e-9

    try:
        lufs = float(pyloudnorm.Meter(ASR).integrated_loudness(y.astype(np.float64)))
    except ValueError:
        lufs = TARGET_LUFS
    name, cam, mode = detect_key(chroma)
    return {"path": str(Path(path).resolve()), "title": Path(path).stem, "duration": dur,
            "start": float(start), "end": float(end), "bpm": 60 / period,
            "key": name, "camelot": cam, "mode": mode,
            "lufs": lufs if np.isfinite(lufs) else TARGET_LUFS,
            "energy": float(np.log10(env.mean() + 1e-6)),
            "grid_in": grid_in, "grid_out": grid_out,
            "novelty": [round(float(v), 3) for v in nov]}


def analyze_cached(path, cache_dir):
    st = os.stat(path)
    tracker = "beat-this" if beat_model() else "librosa"
    sig = f"{ANALYSIS_VERSION}|{tracker}|{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    f = cache_dir / (hashlib.sha1(sig.encode()).hexdigest()[:16] + ".json")
    if f.exists():
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError:
            pass
    out = analyze(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out
