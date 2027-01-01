# /// script
# requires-python = ">=3.10"
# dependencies = ["librosa", "soundfile", "python-stretch", "pyloudnorm", "scipy", "numpy"]
# ///
"""Synthesize songs with known beats, run pasom, measure real alignment error."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
import pasom
SR = 44100
rng = np.random.default_rng(0)

def song(bpm, root, minor, bars, lead):
    beat = 60 / bpm; n = int((lead + bars * 4 * beat + 2) * SR); x = np.zeros(n)
    def add(t, s, g):
        i = int(t * SR); s = s[:max(0, n - i)]; x[i:i+len(s)] += g * s
    T = lambda d: np.arange(int(d * SR)) / SR
    kick = np.sin(2*np.pi*(50*T(.25) + 8*(1-np.exp(-T(.25)*30)))) * np.exp(-T(.25)*14)
    hat = rng.standard_normal(int(.05*SR)) * np.exp(-T(.05)*90)
    snare = rng.standard_normal(int(.15*SR)) * np.exp(-T(.15)*25)
    prog = [0, 8, 3, 10] if minor else [0, 7, 9, 5]
    for b in range(bars * 4):
        t, bar = lead + b * beat, b // 4
        add(t, kick, .9)
        if b % 4 in (1, 3): add(t, snare, .3)
        add(t + beat/2, hat, .25)
        full = 8 <= bar < bars - 8
        deg = prog[bar % 4]; third = 3 if (minor and deg == 0) else 4
        if b % 4 == 0 and (full or bar % 8 >= 4):
            tt = T(4*beat); e = np.exp(-tt*.5)
            for iv in (0, third, 7):
                f = 261.6 * 2 ** ((root+deg+iv)/12 - (1 if root+deg+iv > 11 else 0))
                add(t, np.sin(2*np.pi*f*tt) * e, .1)
        if full: add(t, np.sin(2*np.pi*65.4*2**(((root+deg)%12)/12)*T(beat*.9)), .25)
    return x / np.abs(x).max() * .8

d = Path("testset"); d.mkdir(exist_ok=True)
specs = {"house": (124, 9, True, 64, .7), "deep": (126.5, 4, True, 64, 1.9), "tech": (129, 9, True, 64, .2),
         "half": (63, 0, False, 32, 1.0), "slow": (95, 2, False, 40, .5)}
for k, v in specs.items():
    sf.write(d/f"{k}.wav", song(*v), SR)
subprocess.run(["ffmpeg","-v","error","-y","-i",str(d/"deep.wav"),"-b:a","192k",str(d/"deep.mp3")], check=True); (d/"deep.wav").unlink()
sf.write(d/"ambient.wav", np.cumsum(rng.standard_normal(SR*50))*1e-3 % .3 - .15, SR)
sf.write(d/"silent.wav", np.zeros(SR*40), SR)
sf.write(d/"short.wav", np.zeros(SR*5), SR)
(d/"broken.mp3").write_bytes(b"not audio")
r = subprocess.run([sys.executable, "pasom.py", str(d), "-o", "testout/mix.mp3"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-1500:]); assert r.returncode == 0

plan = json.load(open("testout/mix.plan.json"))
print("\ntrue alignment at each blend (known beat positions):")
for a, b, t in zip(plan["songs"], plan["songs"][1:], plan["transitions"]):
    if t["style"] != "blend": continue
    pa, pb = (60/specs[s["title"]][0] for s in (a, b)); la, lb = specs[a["title"]][4], specs[b["title"]][4]
    err = []
    for frac in (0, .5, 1):
        ta = t["a_out"] + frac*t["seconds"]; tb = t["b_in"] + frac*t["seconds"]*t["speed"]
        ea = ((ta-la)/pa + .5) % 1 - .5; eb = ((tb-lb)/pb + .5) % 1 - .5
        err.append((ea*pa - eb*pb/t["speed"]) * 1000)
    assert max(map(abs, err)) < 10
    print(f"  {a['title']}->{b['title']}: {[round(e,1) for e in err]} ms; downbeats A/B on beat",
          round((t["a_out"]-la)/pa) % 4, round((t["b_in"]-lb)/pb) % 4)

print("\nstretcher timing (clicks through entry()):")
from scipy.signal import butter, sosfiltfilt
beat = 60/124; x = song(124, 9, True, 64, .7).astype(np.float32); x = np.stack([x, x])
def onsets(y, approx):
    e = np.convolve(np.abs(sosfiltfilt(butter(2, [2000, 9000], "band", fs=SR, output="sos"), y)), np.ones(60)/60, "same")
    o = []
    for c in approx:
        i = int(c*SR); w = e[i-4000:i+4500]; o.append((np.argmax(w > .4*w.max()) - 4000)/SR*1000)
    return np.array(o)
for sp in (.94, 1.03, 1.07):
    t = dict(seconds=16*4*beat/sp, speed=sp, b_in=.7)
    y, resume = pasom.entry(x, t, beat)
    k = np.arange(1, 95)+.5; src = .7 + k*beat
    edges = [0, 64*beat] + [64*beat + 8*beat*j for j in range(1, 5)]
    sps = [sp] + [sp + (1-sp)*j/5 for j in range(1, 5)]
    where = np.interp(k*beat, edges, np.cumsum([0]+[(b-a)/s for a, b, s in zip(edges, edges[1:], sps)]))
    e = onsets(y[0], where) - onsets(x[0], src)
    j = 64; print(f"  x{sp}: worst in overlap {abs(e[:j]).max():.1f} ms, worst in glide {abs(e[j:]).max():.1f} ms")
    assert abs(e).max() < 5
y, sr = sf.read("testout/mix.mp3"); print("\npeak", np.abs(y).max().round(3), "dur", round(len(y)/sr), "nan", np.isnan(y).any())
q = np.sqrt(np.convolve((y**2).mean(1), np.ones(sr//2)/(sr//2), "same"))[sr:-4*sr]; print("quietest 0.5s rms", q.min().round(4))

assert len(y) and not np.isnan(y).any() and np.abs(y).max() <= 1
out = Path("testout/ratings.jsonl"); out.unlink(missing_ok=True)
answers = iter(["nine", "4 smooth", "", "2 vocals clash", "q"])
pasom.rate(Path("testout/mix.plan.json"), out, ask=lambda _: next(answers))
rows = [json.loads(l) for l in out.read_text().splitlines()]
assert [r["score"] for r in rows] == [4, 2] and rows[1]["note"] == "vocals clash" and "key_distance" in rows[0]
print("ok")
