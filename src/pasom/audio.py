"""Finding ffmpeg and decoding audio."""
import functools
import shutil
import subprocess

import numpy as np

SR = 44100          # render rate
ASR = 22050         # analysis rate
EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff"}


@functools.cache
def ffmpeg():
    """Path to ffmpeg: the system one, else the copy bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode(path, sr, channels):
    """Decode anything ffmpeg understands to float32, shape (channels, n)."""
    p = subprocess.run(
        [ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"],
        capture_output=True)
    if p.returncode != 0 or not p.stdout:
        msg = p.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(msg[-1] if msg else "no audio decoded")
    x = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, channels).T
    return np.nan_to_num(x).copy()
