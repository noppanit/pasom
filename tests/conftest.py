import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ["PASOM_NO_MODELS"] = "1"        # fast tests never download weights

# Parallel workers compiling librosa into one numba cache corrupt it, and every
# later run then crashes. Give each worker its own. Must run before librosa loads.
if worker := os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "pasom-tests-numba" / worker))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from synth import SPECS, SR, song  # noqa: E402

from pasom import cli  # noqa: E402
from pasom.audio import ffmpeg  # noqa: E402


@pytest.fixture(scope="session")
def mix(tmp_path_factory):
    """One full run of the command line on synthetic songs, plus files it must survive."""
    d = tmp_path_factory.mktemp("set")
    for name, spec in SPECS.items():
        sf.write(d / f"{name}.wav", song(*spec), SR)
    subprocess.run([ffmpeg(), "-v", "error", "-i", str(d / "deep.wav"), "-b:a", "192k", str(d / "deep.mp3")],
                   check=True)
    (d / "deep.wav").unlink()
    noise = np.cumsum(np.random.default_rng(0).standard_normal(SR * 50)) * 1e-3 % .3 - .15
    sf.write(d / "ambient.wav", noise, SR)
    sf.write(d / "silent.wav", np.zeros(SR * 40), SR)
    sf.write(d / "short.wav", np.zeros(SR * 5), SR)
    (d / "broken.mp3").write_bytes(b"not audio")
    out = tmp_path_factory.mktemp("out") / "mix.mp3"
    cli.main([str(d), "-o", str(out)])
    return SimpleNamespace(folder=d, out=out, plan_file=out.with_suffix(".plan.json"))
