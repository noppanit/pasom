"""Decisions: song order and transitions.

This is the part to replace with a learned model later: it takes the signals
from analysis and returns a JSON plan. Nothing here touches audio.
"""
import itertools

import numpy as np

MAX_STRETCH = 0.08      # beyond 8% speed change, stretching gets audible
MAX_JITTER = 0.030      # seconds of beat-grid wobble we accept
MIN_PULSE = 1.5         # onset energy on the beat vs. average
FADE_SECONDS = 6.0      # fallback transition
GLIDE_BARS = 8          # bars to ease back to the song's own tempo


def grid_ok(g):
    return bool(g) and g["jitter"] <= MAX_JITTER and g["pulse"] >= MIN_PULSE and g["meter"] == 4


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
        return sum(c[i][j] for i, j in itertools.pairwise(o))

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
    for a, b in itertools.pairwise(songs):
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
