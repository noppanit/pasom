# Contributing

Thanks for helping. Small pull requests with one idea each are easiest to review.

## Set up

```bash
git clone https://github.com/noppanit/pasom && cd pasom
uv sync
uv run ruff check .
uv run pytest -n auto
```

The fast tests need no downloads. They build songs with known beats, mix them and measure the error in
milliseconds. To also test the real models (this downloads their weights once):

```bash
uv run pytest -m models
```

Set `PASOM_NO_MODELS=1` to run Pasom itself without them.

## Where things live

| File | Job |
| --- | --- |
| `audio.py` | find ffmpeg, decode files |
| `analysis.py` | tempo, beat grid, key, loudness, sections |
| `models.py` | load Beat This! and HTDemucs, or explain why it cannot |
| `stems.py` | split songs into stems and mix them |
| `planning.py` | song order and transitions, as plain JSON. Never touches audio |
| `render.py` | time-stretching, mixing, encoding |
| `tools/check_mix.py` | measure beat alignment, gaps and clipping of a finished mix |

## Ground rules

- **Never commit music, mixes, plans or ratings.** `.gitignore` covers the usual ones.
- Only test with music you have the right to use, and name its source and license in the pull request.
- If you change how something sounds, say what you listened to and what you measured.
- If you change timing, add a test that measures it.
