import subprocess

import numpy as np
import pytest
import soundfile as sf
from synth import SR

from pasom.audio import EXTS, decode, ffmpeg

TONE = np.sin(2 * np.pi * 440 * np.arange(SR * 2) / SR).astype(np.float32) * .5


def make_video(path, tmp_path, sound):
    sf.write(tmp_path / "tone.wav", TONE, SR)
    codecs = ["-c:v", "libvpx", "-c:a", "libopus"] if path.suffix == ".webm" else ["-c:v", "mpeg4", "-c:a", "aac"]
    audio = ["-i", str(tmp_path / "tone.wav")] if sound else []
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=2:r=10",
                    *audio, *(codecs if sound else codecs[:2]), str(path)], check=True)


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".webm", ".mkv"])
def test_video_files_give_their_audio(tmp_path, ext):
    assert ext in EXTS
    make_video(tmp_path / f"clip{ext}", tmp_path, sound=True)
    x = decode(tmp_path / f"clip{ext}", SR, 2)
    assert x.shape[0] == 2 and abs(x.shape[1] / SR - 2) < .1
    spectrum = np.abs(np.fft.rfft(x[0, :SR]))
    assert abs(int(spectrum.argmax()) - 440) <= 1


def test_silent_video_says_why(tmp_path):
    make_video(tmp_path / "mute.mp4", tmp_path, sound=False)
    with pytest.raises(ValueError, match="no audio track"):
        decode(tmp_path / "mute.mp4", SR, 2)


def test_unreadable_file_says_why(tmp_path):
    (tmp_path / "bad.mp3").write_bytes(b"not audio")
    with pytest.raises(ValueError, match="cannot read this file"):
        decode(tmp_path / "bad.mp3", SR, 2)
