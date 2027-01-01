"""Decoding: anything ffmpeg can read becomes float32 samples."""

import subprocess

import numpy as np


def decode(path, sr, channels):
    """Decode anything ffmpeg understands to float32, shape (channels, n)."""
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-ac",
            str(channels),
            "-ar",
            str(sr),
            "-",
        ],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        msg = p.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(msg[-1] if msg else "no audio decoded")
    x = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, channels).T
    return np.nan_to_num(x).copy()
