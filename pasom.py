#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["librosa", "soundfile", "python-stretch", "pyloudnorm", "scipy", "numpy"]
# ///
"""pasom: turn a folder of songs into one continuous, beat-matched DJ mix.

    pip install librosa python-stretch pyloudnorm scipy numpy   (plus ffmpeg)
    python pasom.py ~/Music/my-set -o mix.mp3

Pipeline:  analyze (signals) -> plan (decisions, JSON) -> render (DSP)

The plan is saved next to the mix. Edit it (order, in/out times, style) and
re-render with:  python pasom.py --plan mix.plan.json -o mix2.mp3

After listening, rate each transition:  python pasom.py --rate mix.plan.json
Ratings go to ratings.jsonl, the training data for a learned planner.
"""
import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 44100          # render rate
ASR = 22050         # analysis rate
HOP = 256
EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff"}
ANALYSIS_VERSION = 2

TARGET_LUFS = -14.0
MAX_STRETCH = 0.08      # beyond 8% speed change, stretching gets audible
MAX_JITTER = 0.030      # seconds of beat-grid wobble we accept
MIN_PULSE = 1.5         # onset energy on the beat vs. average
FADE_SECONDS = 6.0      # fallback transition
GLIDE_BARS = 8          # bars to ease back to the song's own tempo
MIN_SONG = 30.0


# ---------------------------------------------------------------- audio I/O

def decode(path, sr, channels):
    """Decode anything ffmpeg understands to float32, shape (channels, n)."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"],
        capture_output=True)
    if p.returncode != 0 or not p.stdout:
        msg = p.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(msg[-1] if msg else "no audio decoded")
    x = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, channels).T
    return np.nan_to_num(x).copy()


# ---------------------------------------------------------------- analysis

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


def fit_grid(beats, env, low_env, chroma, lo, hi):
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
    return {"t0": float(t0 + phase * period), "period": float(period),
            "jitter": jitter, "pulse": pulse}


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
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=ASR, hop_length=HOP,
                                       units="time", trim=False)
    beats = np.asarray(beats, float)

    span = min(60.0, (end - start) / 2)
    grid_in = fit_grid(beats, env, low_env, chroma, start, start + span)
    grid_out = fit_grid(beats, env, low_env, chroma, end - span, end)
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
    sig = f"{ANALYSIS_VERSION}|{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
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


# ---------------------------------------------------------------- planning
# This is the part to replace with a learned model later: it takes the signals
# above and returns decisions. Nothing here touches audio.

def grid_ok(g):
    return bool(g) and g["jitter"] <= MAX_JITTER and g["pulse"] >= MIN_PULSE


def speed_ratio(a, b):
    """Speed to play b at so its beat locks to a (half/double time allowed)."""
    r = b["grid_in"]["period"] / a["grid_out"]["period"]
    return min((r * k for k in (0.5, 1.0, 2.0)), key=lambda v: abs(np.log(v)))


def key_distance(a, b):
    if not a["camelot"] or not b["camelot"]:
        return 2
    d = abs(a["camelot"] - b["camelot"])
    return min(d, 12 - d) + (a["mode"] != b["mode"])


def pair_cost(a, b):
    if grid_ok(a["grid_out"]) and grid_ok(b["grid_in"]):
        s = abs(speed_ratio(a, b) - 1)
        tempo = 25 * s if s <= MAX_STRETCH else 6
    else:
        tempo = 4
    drop = max(0.0, a["energy"] - b["energy"])     # prefer energy to hold or rise
    return tempo + 0.5 * min(key_distance(a, b), 4) + 2 * drop


def order_songs(songs):
    n = len(songs)
    if n < 3:
        return sorted(songs, key=lambda s: s["energy"])
    c = [[pair_cost(a, b) if a is not b else 0 for b in songs] for a in songs]

    def total(o):
        return sum(c[i][j] for i, j in zip(o, o[1:]))

    if n <= 8:
        best = min(itertools.permutations(range(n)), key=total)
        return [songs[i] for i in best]
    routes = []
    for s in range(n):                              # greedy from every start
        o, left = [s], set(range(n)) - {s}
        while left:
            o.append(min(left, key=lambda j: c[o[-1]][j]))
            left.remove(o[-1])
        routes.append(o)
    best = min(routes, key=total)
    improved = True
    while improved:                                 # then move single songs
        improved = False
        for i, j in itertools.permutations(range(n), 2):
            o = best[:]
            o.insert(j, o.pop(i))
            if total(o) < total(best) - 1e-9:
                best, improved = o, True
    return [songs[i] for i in best]


def novelty_at(s, t):
    nov = s["novelty"]
    j = int(round(t * 2))
    return max(nov[max(0, j - 1):j + 2], default=0.0) if j >= 0 else 0.0


def first_downbeat(s):
    g = s["grid_in"]
    bar = 4 * g["period"]
    k = np.ceil((s["start"] - 0.05 - g["t0"]) / bar)
    t = g["t0"] + k * bar
    while t < 0:
        t += bar
    return float(t)


def plan_transition(a, b, a_floor, max_bars):
    """Decide how a hands over to b. a_floor: earliest time a may start leaving."""
    def fade(why):
        d = min(FADE_SECONDS, max(1.0, (a["end"] - a_floor) / 2))
        return {"style": "fade", "why": why, "a_out": a["end"] - d, "b_in": b["start"],
                "seconds": d, "speed": 1.0, "bars": 0}

    if not (grid_ok(a["grid_out"]) and grid_ok(b["grid_in"])):
        who = a["title"] if not grid_ok(a["grid_out"]) else b["title"]
        return fade(f"no steady beat found in '{who}'")
    speed = speed_ratio(a, b)
    if abs(speed - 1) > MAX_STRETCH:
        return fade(f"tempos too far apart ({abs(speed - 1):.0%} stretch needed)")

    g, bar = a["grid_out"], 4 * a["grid_out"]["period"]
    b_in = first_downbeat(b)
    b_room = (b["end"] - b_in) * 0.4
    last = np.floor((a["end"] + 0.05 - g["t0"]) / bar)
    options = []
    for bars in (16, 8, 4):
        if bars > max_bars or bars * bar * speed > b_room:
            continue
        for back in range(0, 13):                   # leave up to 12 bars early
            out = g["t0"] + (last - bars - back) * bar
            if out < a_floor:
                continue
            score = (novelty_at(a, out) + novelty_at(b, b_in + bars * bar * speed)
                     - 0.04 * back + {16: 0.3, 8: 0.2, 4: 0.0}[bars])
            options.append((score, bars, out))
    if not options:
        return fade("song too short for a beat-matched blend")
    _, bars, out = max(options)
    return {"style": "blend", "why": f"{bars} bars, {speed - 1:+.1%} speed",
            "a_out": float(out), "b_in": b_in, "seconds": bars * bar,
            "speed": float(speed), "bars": bars}


def make_plan(songs, max_bars):
    trans, floor = [], songs[0]["start"] + 10
    for a, b in zip(songs, songs[1:]):
        t = plan_transition(a, b, floor, max_bars)
        t["features"] = {"speed_change": round(t["speed"] - 1, 4), "key_distance": key_distance(a, b),
                         "energy_change": round(b["energy"] - a["energy"], 3),
                         "bpm_from": round(a["bpm"], 1), "bpm_to": round(b["bpm"], 1)}
        trans.append(t)
        glide = GLIDE_BARS * 4 * b["grid_in"]["period"] if t["style"] == "blend" else 0
        floor = t["b_in"] + t["seconds"] * t["speed"] + glide + 2
    keep = ("path", "title", "bpm", "key", "camelot", "mode", "lufs", "start", "end", "duration")
    return {"songs": [{k: s[k] for k in keep} | {"beat": s["grid_in"]["period"] if s["grid_in"] else 0.5}
                      for s in songs], "transitions": trans}


def check_plan(plan):
    """Plans can be hand-edited, so validate before spending time rendering."""
    S, T = plan["songs"], plan["transitions"]
    if not S:
        raise ValueError("plan has no songs")
    if len(T) != len(S) - 1:
        raise ValueError(f"{len(S)} songs need {len(S) - 1} transitions, found {len(T)}")
    for i, t in enumerate(T):
        a, b = S[i], S[i + 1]
        if t["style"] not in ("blend", "fade"):
            raise ValueError(f"transition {i + 1}: style must be 'blend' or 'fade'")
        if t["seconds"] <= 0 or not 0.5 <= t["speed"] <= 2:
            raise ValueError(f"transition {i + 1}: bad seconds or speed")
        begin = T[i - 1]["b_in"] + T[i - 1]["seconds"] * T[i - 1]["speed"] if i else a["start"]
        if t["a_out"] < begin:
            raise ValueError(f"transition {i + 1}: '{a['title']}' leaves before it has fully entered")
        if t["a_out"] + t["seconds"] > a["duration"] + 0.5:
            raise ValueError(f"transition {i + 1}: '{a['title']}' runs out of audio")
        if t["b_in"] < 0 or t["b_in"] + t["seconds"] * t["speed"] > b["duration"]:
            raise ValueError(f"transition {i + 1}: bad b_in for '{b['title']}'")


# ---------------------------------------------------------------- rendering

def fit_length(x, n):
    return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def take(x, t0, n):
    i = int(round(t0 * SR))
    return fit_length(x[:, i:i + n], n)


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
    parts = [(src, t["speed"])] + [(2 * bar, t["speed"] + (1 - t["speed"]) * (k + 1) / (steps + 1))
                                   for k in range(steps)]
    join = int(0.02 * SR)
    out, pos = None, t["b_in"]
    for length, speed in parts:
        n = int(round(length / speed * SR))
        lead = join if out is not None else 0       # overlap for a click-free join
        seg = stretch(x, pos - lead / SR * speed, n + lead, speed)
        out = seg if out is None else splice(out, seg, join)
        pos += length
    return out, pos


def stretch(x, t0, n_out, speed):
    """n_out samples starting at source time t0, played at speed, pitch kept."""
    from python_stretch import Signalsmith
    pad = 0.2                                       # context so edges stay clean
    src = take(np.pad(x, ((0, 0), (SR, 0))), t0 + 1 - pad, int((n_out / SR * speed + 2 * pad) * SR))
    st = Signalsmith.Stretch()
    st.preset(2, SR)
    st.setTimeFactor(speed)
    y = np.asarray(st.process(np.ascontiguousarray(src)), np.float32)
    i = int(round(pad / speed * SR))
    return fit_length(y[:, i:i + n_out], n_out)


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
    ramp = 0.05 * SR / n                            # 50 ms swap, avoids a click
    swap = np.clip((p - 0.5) / ramp + 0.5, 0, 1)
    return ah * down + bh * up + al * np.sqrt(1 - swap) + bl * np.sqrt(swap)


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
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
         "-af", "alimiter=limit=0.89:attack=5:release=80:level=disabled:latency=1",
         "-ar", str(SR), *codec[out.suffix.lower()], str(part)], stdin=subprocess.PIPE)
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
                raise ValueError(f"'{s['title']}' has no room between its two transitions; "
                                 "move a_out later in the plan")
            if head.shape[1]:
                emit(splice(head, x[:, max(0, r - join):e], join))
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


# ---------------------------------------------------------------- ratings

def rate(plan_file, ratings_file, ask=input):
    """Ask for a 1-5 score per transition and append them as JSON lines."""
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    S, saved = plan["songs"], 0
    print("Score each transition 1 (bad) to 5 (great), then an optional note, "
          "like '2 vocals clash'.\nEnter skips, q quits.\n")
    for i, t in enumerate(plan["transitions"]):
        at = clock(t["at"]) if "at" in t else "?"
        while True:
            try:
                raw = ask(f"{at}  {S[i]['title']} -> {S[i + 1]['title']}: ").strip()
            except (EOFError, KeyboardInterrupt):
                raw = "q"
            score, _, note = raw.partition(" ")
            if raw == "" or raw.lower() == "q" or score in {"1", "2", "3", "4", "5"}:
                break
            print("  Start with a number from 1 to 5.")
        if raw.lower() == "q":
            break
        if not raw:
            continue
        row = {"score": int(score), "note": note.strip(), "from": S[i]["title"], "to": S[i + 1]["title"],
               "style": t["style"], "bars": t["bars"], "seconds": round(t["seconds"], 2),
               "a_out": t["a_out"], "b_in": t["b_in"], **t.get("features", {}),
               "mix": plan_file.name, "rated_at": int(time.time())}
        with ratings_file.open("a", encoding="utf-8") as f:     # saved as you go
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved += 1
    print(f"\nSaved {saved} rating{'s' * (saved != 1)} to {ratings_file}")


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="folder of audio files")
    ap.add_argument("-o", "--out", type=Path, default=Path("mix.mp3"))
    ap.add_argument("--keep-order", action="store_true", help="use filename order instead of choosing one")
    ap.add_argument("--max-bars", type=int, default=16, choices=(4, 8, 16), help="longest blend")
    ap.add_argument("--plan", type=Path, help="render a saved or edited plan")
    ap.add_argument("--dry-run", action="store_true", help="write the plan, skip audio")
    ap.add_argument("--rate", type=Path, metavar="PLAN", help="score the transitions of a finished mix")
    ap.add_argument("--ratings", type=Path, default=Path("ratings.jsonl"), help="where scores are saved")
    args = ap.parse_args()
    for f in (args.plan, args.rate):
        if f and not f.is_file():
            sys.exit(f"Plan not found: {f}")
    if args.rate:
        return rate(args.rate, args.ratings)
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it first (macOS: brew install ffmpeg).")
    if bool(args.folder) == bool(args.plan):
        sys.exit("Give either a folder of songs or --plan FILE.")

    if args.plan:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
    else:
        if not args.folder.is_dir():
            sys.exit(f"Not a folder: {args.folder}")
        files = sorted(p for p in args.folder.iterdir()
                       if p.suffix.lower() in EXTS and not p.name.startswith(".")
                       and p.resolve() != args.out.resolve())
        songs = []
        for k, p in enumerate(files, 1):
            print(f"  analyzing {k}/{len(files)}: {p.name}", flush=True)
            try:
                songs.append(analyze_cached(p, args.folder / ".pasom-cache"))
            except Exception as e:                  # one bad file shouldn't kill the set
                print(f"    skipped: {e}", file=sys.stderr)
        if len(songs) < 2:
            sys.exit(f"Need at least 2 usable songs, found {len(songs)}.")
        plan = make_plan(songs if args.keep_order else order_songs(songs), args.max_bars)

    try:
        check_plan(plan)
    except (ValueError, KeyError) as e:
        sys.exit(f"Plan problem: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plan_file = args.out.with_suffix(".plan.json")

    def save_plan():
        plan_file.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    save_plan()
    starts = None
    if not args.dry_run:
        try:
            starts, total = render(plan, args.out)
        except (ValueError, RuntimeError) as e:
            sys.exit(f"Render failed: {e}")
        for t, at in zip(plan["transitions"], starts[1:]):
            t["at"] = round(at, 2)                  # where to listen when rating
        save_plan()

    lines = []
    for i, s in enumerate(plan["songs"]):
        cam = f"{s['camelot']}{s['mode']}" if s["camelot"] else "?"
        lines.append(f"{clock(starts[i]) if starts else '-'}  {s['title']}  [{s['bpm']:.0f} BPM, {s['key']} / {cam}]")
        if i < len(plan["transitions"]):
            t = plan["transitions"][i]
            lines.append(f"           -> {t['style']}: {t['why']}")
    text = "\n".join(lines)
    print("\n" + text)
    if starts:
        args.out.with_suffix(".tracklist.txt").write_text(text + "\n", encoding="utf-8")
        print(f"\n{args.out}  ({clock(total)})")


if __name__ == "__main__":
    main()
