import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from synth import SR, song

SPECS = {  # title: (bpm, root, minor, bars, lead)
    "house": (124, 9, True, 48, 0.7),
    "deep": (126.5, 4, True, 48, 1.9),
    "tech": (129, 9, True, 48, 0.2),
    "half": (63, 0, False, 24, 1.0),
    "slow": (95, 2, False, 40, 0.5),
}


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    d = tmp_path_factory.mktemp("library")
    for name, spec in SPECS.items():
        sf.write(d / f"{name}.wav", song(*spec), SR)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", d / "deep.wav", "-b:a", "192k", d / "deep.mp3"], check=True
    )
    (d / "deep.wav").unlink()
    noise = np.random.default_rng(1).standard_normal(SR * 40)
    sf.write(d / "ambient.wav", np.cumsum(noise) * 1e-3 % 0.3 - 0.15, SR)
    sf.write(d / "silent.wav", np.zeros(SR * 40), SR)
    sf.write(d / "short.wav", np.zeros(SR * 5), SR)
    (d / "broken.mp3").write_bytes(b"not audio")
    return d


def pasom(*args):
    return subprocess.run([sys.executable, "-m", "pasom", *map(str, args)], capture_output=True, text=True)


@pytest.fixture(scope="session")
def mix(library, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "mix.mp3"
    r = pasom(library, "-o", out)
    assert r.returncode == 0, r.stderr
    return {"out": out, "plan": json.loads(out.with_suffix(".plan.json").read_text()), "log": r}
