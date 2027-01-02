"""Optional neural models. Pasom works without them, just less accurately."""
import functools
import logging
import os

log = logging.getLogger("pasom")


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@functools.cache
def beat_model():
    """Beat This!, or None (with a warning) if it can't load. Weights download on first use."""
    try:
        if os.environ.get("PASOM_NO_MODELS"):
            raise RuntimeError("PASOM_NO_MODELS is set")
        from beat_this.inference import Audio2Beats
        return Audio2Beats(checkpoint_path="final0", device=device(), dbn=False)
    except Exception as e:                          # missing package, no network, bad download, ...
        log.warning("Beat This! is unavailable, so beats come from librosa and may be less accurate (%s)", e)
        return None


@functools.cache
def separator():
    """HTDemucs, or None (with a warning) if it can't load. Weights download on first use."""
    try:
        if os.environ.get("PASOM_NO_MODELS"):
            raise RuntimeError("PASOM_NO_MODELS is set")
        from demucs.api import Separator
        return Separator("htdemucs", device=device(), progress=False)
    except Exception as e:
        log.warning("HTDemucs is unavailable, so blends use EQ only and two voices may overlap (%s)", e)
        return None
