"""Audio: time-stretching, transitions and encoding."""
import subprocess

import numpy as np

from .analysis import TARGET_LUFS
from .audio import SR, decode, ffmpeg
from .planning import a_ends, b_resumes, ramp
from .stems import mix_stems, pick_vocal_switch, separate, vocals, without_vocals

JOIN = int(0.02 * SR)   # crossfade wherever two pieces of audio meet


def fit_length(x, n):
    return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def take(x, t0, n):
    i = int(round(t0 * SR))
    return fit_length(x[:, i:i + n], n)


def edges(t):
    """Sample positions of the bar lines of a blend, first and last included."""
    return np.round(np.concatenate([[0], np.cumsum(ramp(t))]) * SR).astype(int)


def warp(x, start, bar, lines):
    """Play x from `start`, fitting each source bar of `bar` seconds between two of the given bar lines."""
    out = np.zeros((x.shape[0], 0), np.float32)
    for k, n in enumerate(np.diff(lines)):
        speed = bar * SR / n
        lead = JOIN if k else 0                     # start early, so bars join without a click
        t0 = start + k * bar - lead / SR * speed
        seg = take(x, t0, n + lead) if abs(speed - 1) < 2e-4 else stretch(x, t0, n + lead, speed)
        out = splice(out, seg, JOIN) if k else seg
    return out


def stretch(x, t0, n_out, speed):
    """n_out samples starting at source time t0, played at speed, pitch kept."""
    from python_stretch import Signalsmith
    pad = 0.2                                       # context so edges stay clean
    src = take(np.pad(x, ((0, 0), (SR, 0))), t0 + 1 - pad, int((n_out / SR * speed + 2 * pad) * SR))
    st = Signalsmith.Stretch()
    st.preset(x.shape[0], SR)          # must match, or it reads out of bounds
    st.setTimeFactor(speed)
    y = np.asarray(st.process(np.ascontiguousarray(src)), np.float32)
    i = int(round(pad / speed * SR))
    return fit_length(y[:, i:i + n_out], n_out)


def bass_split(x, hz=180):
    from scipy.signal import butter, sosfiltfilt
    low = sosfiltfilt(butter(2, hz, "low", fs=SR, output="sos"), x, axis=1).astype(np.float32)
    return low, x - low


def eq_blend(a, b, mid):
    """Bring b in without bass, swap basslines at sample `mid` (a downbeat), then fade a out."""
    n = a.shape[1]
    i = np.arange(n, dtype=np.float32)
    up = np.sin(np.clip(i / mid, 0, 1) * np.pi / 2)
    down = np.cos(np.clip((i - mid) / (n - mid), 0, 1) * np.pi / 2)
    swap = np.clip((i - mid) / (0.05 * SR) + 0.5, 0, 1)     # 50 ms, avoids a click
    al, ah = bass_split(a)
    bl, bh = bass_split(b)
    return ah * down + bh * up + al * np.sqrt(1 - swap) + bl * np.sqrt(swap)


def echo_out(x, t):
    """Cut x on a downbeat and let its last beat repeat, quieter and thinner each time.

    Once the next song is in, the repeats carry no voice."""
    beat, cut = int(round(t["beat"] * SR)), int(round(t["a_out"] * SR))
    last = take(x, t["a_out"] - (beat + JOIN) / SR, beat + JOIN)
    split = separate(x, t["a_out"] - t["beat"], t["beat"])
    unsung = take(without_vocals(split[0]), t["a_out"] - (beat + JOIN) / SR - split[1], beat + JOIN) if split else last
    t["mixed_with"] = "stems" if split else "eq"
    out = x[:, cut - JOIN:cut]
    repeats = int(round(t["seconds"] / t["beat"]))
    for k in range(1, repeats + 1):
        low, high = bass_split(last if k <= repeats // 2 else unsung, 400)
        out = splice(out, (high + low * 0.75 ** k) * 0.85 ** k, JOIN)
    n = int(round(t["seconds"] * SR))
    hold = np.clip(2 - 2 * np.arange(n, dtype=np.float32) / n, 0, 1)    # fades once the next song is in
    return fit_length(out[:, JOIN:], n) * hold


def transition(a, b, t):
    """The audio from the moment a starts leaving until b plays alone."""
    n = int(round(t["seconds"] * SR))
    if t["style"] == "echo":
        out = echo_out(a, t)
        drop = n - int(round((b_resumes(t) - t["b_in"]) * SR))
        entry = take(b, t["b_in"], n - drop)
        entry[:, :200] *= np.linspace(0, 1, 200, dtype=np.float32)
        out[:, drop:] += entry
        return out

    blend = t["style"] == "blend"
    if blend:
        lines = edges(t)
        mid = lines[t["bars"] // 2]
        beats = np.interp(np.arange(4 * t["bars"]) / 4, np.arange(t["bars"] + 1), lines)
        candidates = [int(i) for i in beats if mid * 0.7 <= i <= n * 0.9]

    def laid_out(x, start, bar):
        return warp(x, start, bar, lines) if blend else take(x, start, n)

    sa = separate(a, t["a_out"], a_ends(t) - t["a_out"])
    sb = separate(b, t["b_in"], b_resumes(t) - t["b_in"]) if sa else None
    t["mixed_with"] = "stems" if sb else "eq"
    if sb:
        a, b = (laid_out(x, start - at, bar) for (x, at), start, bar in (
            (sa, t["a_out"], t.get("a_bar")), (sb, t["b_in"], t.get("b_bar"))))
        if not blend:
            mid, candidates = n // 2, list(range(n // 4, 3 * n // 4, SR // 10))
        switch = pick_vocal_switch(vocals(a), vocals(b), candidates)
        t["vocals_switch"] = round(switch / SR, 2)  # seconds into the transition
        return mix_stems(a, b, mid, switch, swap_rhythm=blend)

    a, b = laid_out(a, t["a_out"], t.get("a_bar")), laid_out(b, t["b_in"], t.get("b_bar"))
    if blend:
        return eq_blend(a, b, mid)
    p = np.linspace(0, np.pi / 2, n, dtype=np.float32)
    return a * np.cos(p) + b * np.sin(p)


def splice(x, y, n):
    """Join x and y with an n-sample crossfade; y starts n samples early."""
    if x.shape[1] < n or y.shape[1] < n:
        return np.concatenate([x, y[:, min(n, y.shape[1]):]], axis=1)
    p = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([x[:, :-n], x[:, -n:] * (1 - p) + y[:, :n] * p, y[:, n:]], axis=1)


def clock(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render(plan, out):
    S, T = plan["songs"], plan["transitions"]
    codec = {".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"], ".m4a": ["-c:a", "aac", "-b:a", "256k"],
             ".flac": ["-c:a", "flac"], ".wav": ["-c:a", "pcm_s16le", "-rf64", "auto"]}
    if out.suffix.lower() not in codec:
        raise ValueError("output must end in .mp3, .m4a, .flac or .wav")
    part = out.with_name(out.stem + ".part" + out.suffix)
    # Stream to the encoder so a 3-hour mix doesn't have to fit in memory.
    ff = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
         "-af", "alimiter=limit=0.89:attack=5:release=80:level=disabled:latency=1",
         "-ar", str(SR), *codec[out.suffix.lower()], str(part)], stdin=subprocess.PIPE)
    written, starts = 0, []

    def emit(x):
        nonlocal written
        ff.stdin.write(np.ascontiguousarray(x.T, dtype=np.float32).tobytes())
        written += x.shape[1]

    previous = None
    try:
        for i, s in enumerate(S):
            print(f"  rendering {i + 1}/{len(S)}: {s['title']}", flush=True)
            x = decode(s["path"], SR, 2) * np.float32(10 ** (np.clip(TARGET_LUFS - s["lufs"], -15, 12) / 20))
            begin = max(0.0, s["start"] - 0.1)
            starts.append(written / SR)
            if i:
                t = T[i - 1]
                if t["style"] == "echo":
                    starts[-1] += t["seconds"] / 2
                body = transition(previous, x, t)
                begin = b_resumes(t)
            stop = T[i]["a_out"] if i < len(T) else min(s["duration"], s["end"] + 3)
            r, e = int(round(begin * SR)), int(round(stop * SR))
            if e < r:
                raise ValueError(f"'{s['title']}' has no room between its two transitions; "
                                 "move a_out later in the plan")
            emit(splice(body, x[:, max(0, r - JOIN):e], JOIN) if i else x[:, r:e])
            previous = x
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
