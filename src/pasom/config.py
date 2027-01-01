"""Numbers that shape how a mix sounds, in one place."""

SR = 44100  # render rate
ASR = 22050  # analysis rate
HOP = 256
EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff"}
ANALYSIS_VERSION = 2

TARGET_LUFS = -14.0
MAX_STRETCH = 0.08  # beyond 8% speed change, stretching gets audible
MAX_JITTER = 0.030  # seconds of beat-grid wobble we accept
MIN_PULSE = 1.5  # onset energy on the beat vs. average
FADE_SECONDS = 6.0  # fallback transition
GLIDE_BARS = 8  # bars to ease back to the song's own tempo
MIN_SONG = 30.0
