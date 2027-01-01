"""Sound: turn a plan into audio."""

import subprocess

import numpy as np

from .audio import decode
from .config import GLIDE_BARS, SR, TARGET_LUFS


def fit_length(x, n):
    return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def take(x, t0, n):
    i = int(round(t0 * SR))
    return fit_length(x[:, i : i + n], n)


def entry(x, t, beat):
    """Incoming song: overlap at the matched speed, then glide to its own tempo.

    Returns (audio, source time where untouched audio resumes)."""
    n_over = int(round(t["seconds"] * SR))
    src = t["seconds"] * t["speed"]
    if abs(t["speed"] - 1) < 2e-4:
        return take(x, t["b_in"], n_over), t["b_in"] + src
    bar = 4 * beat
    avail = x.shape[1] / SR - (t["b_in"] + src)
    steps = max(0, min(GLIDE_BARS // 2, int(avail / (2 * bar)) - 1))
    parts = [(src, t["speed"])] + [
        (2 * bar, t["speed"] + (1 - t["speed"]) * (k + 1) / (steps + 1)) for k in range(steps)
    ]
    join = int(0.02 * SR)
    out, pos = None, t["b_in"]
    for length, speed in parts:
        n = int(round(length / speed * SR))
        lead = join if out is not None else 0  # overlap for a click-free join
        seg = stretch(x, pos - lead / SR * speed, n + lead, speed)
        out = seg if out is None else splice(out, seg, join)
        pos += length
    return out, pos


def stretch(x, t0, n_out, speed):
    """n_out samples starting at source time t0, played at speed, pitch kept."""
    from python_stretch import Signalsmith

    pad = 0.2  # context so edges stay clean
    src = take(np.pad(x, ((0, 0), (SR, 0))), t0 + 1 - pad, int((n_out / SR * speed + 2 * pad) * SR))
    st = Signalsmith.Stretch()
    st.preset(2, SR)
    st.setTimeFactor(speed)
    y = np.asarray(st.process(np.ascontiguousarray(src)), np.float32)
    i = int(round(pad / speed * SR))
    return fit_length(y[:, i : i + n_out], n_out)


def bass_split(x, hz=180):
    from scipy.signal import butter, sosfiltfilt

    low = sosfiltfilt(butter(2, hz, "low", fs=SR, output="sos"), x, axis=1).astype(np.float32)
    return low, x - low


def overlap(a, b, t):
    n = a.shape[1]
    p = np.linspace(0, 1, n, dtype=np.float32)
    if t["style"] == "fade":
        return a * np.cos(p * np.pi / 2) + b * np.sin(p * np.pi / 2)
    # Bring b in without bass, swap basslines on the middle downbeat, fade a out.
    al, ah = bass_split(a)
    bl, bh = bass_split(b)
    up = np.sin(np.clip(p * 2, 0, 1) * np.pi / 2)
    down = np.cos(np.clip(p * 2 - 1, 0, 1) * np.pi / 2)
    ramp = 0.05 * SR / n  # 50 ms swap, avoids a click
    swap = np.clip((p - 0.5) / ramp + 0.5, 0, 1)
    return ah * down + bh * up + al * np.sqrt(1 - swap) + bl * np.sqrt(swap)


def splice(x, y, n):
    """Join x and y with an n-sample crossfade; y starts n samples early."""
    if x.shape[1] < n or y.shape[1] < n:
        return np.concatenate([x, y[:, min(n, y.shape[1]) :]], axis=1)
    p = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([x[:, :-n], x[:, -n:] * (1 - p) + y[:, :n] * p, y[:, n:]], axis=1)


def render(plan, out):
    S, T = plan["songs"], plan["transitions"]
    codec = {
        ".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
        ".m4a": ["-c:a", "aac", "-b:a", "256k"],
        ".flac": ["-c:a", "flac"],
        ".wav": ["-c:a", "pcm_s16le", "-rf64", "auto"],
    }
    if out.suffix.lower() not in codec:
        raise ValueError("output must end in .mp3, .m4a, .flac or .wav")
    part = out.with_name(out.stem + ".part" + out.suffix)
    # Stream to the encoder so a 3-hour mix doesn't have to fit in memory.
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            "2",
            "-i",
            "-",
            "-af",
            "alimiter=limit=0.89:attack=5:release=80:level=disabled:latency=1",
            "-ar",
            str(SR),
            *codec[out.suffix.lower()],
            str(part),
        ],
        stdin=subprocess.PIPE,
    )
    written, tail, starts = 0, None, []

    def emit(x):
        nonlocal written
        ff.stdin.write(np.ascontiguousarray(x.T, dtype=np.float32).tobytes())
        written += x.shape[1]

    join = int(0.02 * SR)
    try:
        for i, s in enumerate(S):
            print(f"  rendering {i + 1}/{len(S)}: {s['title']}", flush=True)
            x = decode(s["path"], SR, 2) * np.float32(10 ** (np.clip(TARGET_LUFS - s["lufs"], -15, 12) / 20))
            starts.append(written / SR)
            if i:
                t = T[i - 1]
                head, resume = entry(x, t, s["beat"])
                n = tail.shape[1]
                emit(overlap(tail, head[:, :n], t))
                head = head[:, n:]
            else:
                head, resume = np.zeros((2, 0), np.float32), max(0.0, s["start"] - 0.1)
            stop = T[i]["a_out"] if i < len(T) else min(s["duration"], s["end"] + 3)
            r, e = int(round(resume * SR)), int(round(stop * SR))
            if e < r:
                raise ValueError(
                    f"'{s['title']}' has no room between its two transitions; move a_out later in the plan"
                )
            if head.shape[1]:
                emit(splice(head, x[:, max(0, r - join) : e], join))
            else:
                emit(x[:, r:e])
            if i < len(T):
                tail = take(x, stop, int(round(T[i]["seconds"] * SR)))
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")
    except BaseException:
        ff.kill()
        ff.wait()
        part.unlink(missing_ok=True)
        raise
    part.replace(out)
    return starts, written / SR
