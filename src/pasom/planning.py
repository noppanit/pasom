"""Decisions: song order and transitions.

This is the part to replace with a learned model later: it takes the signals
from analysis and returns a JSON plan. Nothing here touches audio.
"""
import itertools

import numpy as np

from .analysis import MAX_JITTER

MAX_GAP = 0.30          # tempos further apart than this get an echo-out instead of a blend
MAX_STEP = 0.05         # most the tempo may change from one bar to the next
MIN_PULSE = 1.5         # onset energy on the beat vs. average
FADE_SECONDS = 6.0      # crossfade, when a song has no steady beat
ECHO_BEATS = 4          # the outgoing song echoes alone this long, then the next one drops in


def grid_ok(g):
    return bool(g) and g["jitter"] <= MAX_JITTER and g["pulse"] >= MIN_PULSE


def matched_beat(a, b):
    """b's beat length, counted in half or double time if that is closer to a's tempo."""
    pa, pb = a["grid_out"]["period"], b["grid_in"]["period"]
    return min((pb * k for k in (1.0, 0.5, 2.0)), key=lambda p: abs(np.log(p / pa)))


def tempo_gap(a, b):
    """How far apart the tempos are after matching: 0.1 means 10% faster or slower."""
    return float(np.exp(abs(np.log(matched_beat(a, b) / a["grid_out"]["period"]))) - 1)


def ramp(t):
    """Length in the mix of each bar of a blend: starts at song a's tempo, ends at song b's."""
    n = t["bars"]
    return t["a_bar"] * (t["b_bar"] / t["a_bar"]) ** (np.arange(n) / max(1, n - 1))


def key_distance(a, b):
    if not a["camelot"] or not b["camelot"]:
        return 2
    d = abs(a["camelot"] - b["camelot"])
    return min(d, 12 - d) + (a["mode"] != b["mode"])


def pair_cost(a, b):
    if grid_ok(a["grid_out"]) and grid_ok(b["grid_in"]):
        gap = tempo_gap(a, b)
        tempo = 10 * gap if gap <= MAX_GAP else 5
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
    bar = g["meter"] * g["period"]
    t = g["t0"] + np.ceil((max(s["start"], g["from"]) - 0.05 - g["t0"]) / bar) * bar
    return float(t if t >= 0 else t + bar)


def plan_transition(a, b, a_floor, max_bars):
    """Decide how a hands over to b. a_floor: earliest time a may start leaving."""
    if not (grid_ok(a["grid_out"]) and grid_ok(b["grid_in"])):
        who = a["title"] if not grid_ok(a["grid_out"]) else b["title"]
        d = min(FADE_SECONDS, max(1.0, (a["end"] - a_floor) / 2))
        return {"style": "fade", "why": f"no steady beat found in '{who}'",
                "a_out": a["end"] - d, "b_in": b["start"], "seconds": d, "bars": 0}

    g = a["grid_out"]
    a_bar, b_bar = g["meter"] * g["period"], 4 * matched_beat(a, b)
    gap, b_in = tempo_gap(a, b), first_downbeat(b)
    first_bar = np.ceil((max(a_floor, g["from"]) - g["t0"]) / a_bar)
    last_bar = np.floor((min(a["end"], g["to"]) + 0.05 - g["t0"]) / a_bar)

    def echo(why):
        # Leave on the strongest section change near the end.
        bars = np.arange(max(first_bar, last_bar - 16), last_bar + 1)
        outs = g["t0"] + (bars if len(bars) else np.array([last_bar])) * a_bar
        out = max(outs, key=lambda t: novelty_at(a, t) - 0.01 * (outs[-1] - t) / a_bar)
        return {"style": "echo", "why": why, "a_out": float(out), "b_in": b_in, "bars": 0,
                "beat": g["period"], "seconds": 2 * ECHO_BEATS * g["period"]}

    if g["meter"] != 4 or b["grid_in"]["meter"] != 4:
        return echo("the songs count their bars differently")
    if gap > MAX_GAP:
        return echo(f"tempos {gap:.0%} apart, too far to blend")
    options = []
    for bars in (16, 8, 4):
        step = gap / (bars - 1)
        if bars > max_bars or step > MAX_STEP or bars * b_bar > (b["end"] - b_in) * 0.4:
            continue
        for back in range(0, 13):                   # leave up to 12 bars early
            if last_bar - bars - back < first_bar:
                break
            out = g["t0"] + (last_bar - bars - back) * a_bar
            score = (novelty_at(a, out) + novelty_at(b, b_in + bars * b_bar)
                     - 0.04 * back - 15 * step + {16: 0.3, 8: 0.2, 4: 0.0}[bars])
            options.append((score, bars, out))
    if not options:
        return echo("not enough room for a beat-matched blend")
    _, bars, out = max(options)
    t = {"style": "blend", "why": f"{bars} bars, {240 / a_bar:.0f} to {240 / b_bar:.0f} BPM",
         "a_out": float(out), "b_in": b_in, "bars": bars, "a_bar": float(a_bar), "b_bar": float(b_bar)}
    return t | {"seconds": float(ramp(t).sum())}


def b_resumes(t):
    """Time in song b at which the transition is over and b plays on untouched."""
    if t["style"] == "blend":
        return t["b_in"] + t["bars"] * t["b_bar"]
    return t["b_in"] + t["seconds"] / (2 if t["style"] == "echo" else 1)


def a_ends(t):
    """Time in song a after which it is no longer needed."""
    if t["style"] == "blend":
        return t["a_out"] + t["bars"] * t["a_bar"]
    return t["a_out"] + (t["seconds"] if t["style"] == "fade" else 0)


def make_plan(songs, max_bars):
    trans, floor = [], songs[0]["start"] + 10
    for a, b in itertools.pairwise(songs):
        t = plan_transition(a, b, floor, max_bars)
        matched = grid_ok(a["grid_out"]) and grid_ok(b["grid_in"])
        t["features"] = {"tempo_gap": round(tempo_gap(a, b), 4) if matched else None,
                         "key_distance": key_distance(a, b),
                         "energy_change": round(b["energy"] - a["energy"], 3),
                         "bpm_from": round(a["bpm"], 1), "bpm_to": round(b["bpm"], 1)}
        trans.append(t)
        floor = b_resumes(t) + 2
    keep = ("path", "title", "bpm", "key", "camelot", "mode", "lufs", "start", "end", "duration")
    return {"songs": [{k: s[k] for k in keep} for s in songs], "transitions": trans}


def check_plan(plan):
    """Plans can be hand-edited, so validate before spending time rendering."""
    S, T = plan["songs"], plan["transitions"]
    if not S:
        raise ValueError("plan has no songs")
    if len(T) != len(S) - 1:
        raise ValueError(f"{len(S)} songs need {len(S) - 1} transitions, found {len(T)}")
    for i, t in enumerate(T):
        a, b = S[i], S[i + 1]
        if t["style"] not in ("blend", "echo", "fade"):
            raise ValueError(f"transition {i + 1}: style must be 'blend', 'echo' or 'fade'")
        if t["style"] == "blend":
            if t["bars"] < 2 or min(t["a_bar"], t["b_bar"]) <= 0 or not 0.5 <= t["a_bar"] / t["b_bar"] <= 2:
                raise ValueError(f"transition {i + 1}: bad bars, a_bar or b_bar")
            t["seconds"] = float(ramp(t).sum())     # may have been edited
        if t["seconds"] <= 0:
            raise ValueError(f"transition {i + 1}: bad seconds")
        if t["a_out"] < (b_resumes(T[i - 1]) if i else a["start"]):
            raise ValueError(f"transition {i + 1}: '{a['title']}' leaves before it has fully entered")
        if a_ends(t) > a["duration"] + 0.5:
            raise ValueError(f"transition {i + 1}: '{a['title']}' runs out of audio")
        if t["b_in"] < 0 or b_resumes(t) > b["duration"]:
            raise ValueError(f"transition {i + 1}: bad b_in for '{b['title']}'")
