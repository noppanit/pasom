<p align="center"><img src="docs/logo.svg" alt="Pasom" width="380"></p>

<p align="center">Drop in a few songs. Get back one continuous DJ mix.</p>

<p align="center">
  <a href="https://github.com/noppanit/pasom/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/noppanit/pasom/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-7A6FF0"></a>
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%20to%203.13-0E9AA7">
</p>

*Pasom (ผสม) is Thai for "mix".*

Turn a folder of songs into one continuous, beat-matched DJ mix, then teach it your style.

Pasom finds the tempo, key and structure of each song, picks an order, lines up the beats, glides from one tempo to the next, swaps the drums and bass halfway through each blend and evens out the volume.

## Use it

You need [uv](https://docs.astral.sh/uv/). It installs everything else, including ffmpeg if you don't have it.

```bash
uv run pasom ~/Music/my-set -o mix.mp3
```

Pasom reads mp3, wav, flac, m4a, aac, ogg, opus and aiff, and uses the audio track of mp4, mov, webm and mkv videos.

You get three files:

- `mix.mp3`, the mix
- `mix.tracklist.txt`, when each song starts and why each transition was chosen
- `mix.plan.json`, every decision, which you can edit and render again

```bash
uv run pasom --plan mix.plan.json -o mix2.mp3
```

Add `--keep-order` to use filename order, `--max-bars 8` for shorter blends, or `--dry-run` to see the plan without rendering.

## Teach it your style

Listen to the mix, then score each transition from 1 to 5:

```bash
uv run pasom --rate mix.plan.json
```

Scores and notes are added to `ratings.jsonl`. Nothing learns from them yet. They are the training data for the next step.

## How it works

```
songs -> signals -> plan (JSON) -> audio
         Beat This!  rules today   time-stretch, EQ, limiter
         librosa     a model later
```

Beats and downbeats come from the [Beat This!](https://github.com/CPJKU/beat_this) model. Its weights (80 MB), and those of HTDemucs, download on first use. If it can't load, Pasom warns you and uses librosa. An NVIDIA or Apple GPU is used when PyTorch can see one.

The planner never touches audio, so a trained model can replace the rules without changing anything else.

How two songs meet depends on their tempos, after checking whether half or double time fits better:

| Tempo gap | Transition |
| --- | --- |
| up to 30% | **Blend**, 4 to 16 bars. Both songs speed up or slow down together, a little on every bar line, from the first song's tempo to the second's. Drums and bass swap on the middle downbeat |
| more, or different bar lengths | **Echo-out**. The first song cuts on a downbeat, its last beat echoes for a bar, and the next song drops in |
| no steady beat | 6-second crossfade |

Around each transition, [HTDemucs](https://github.com/adefossez/demucs) splits both songs into drums, bass, vocals and the rest. Only one song's vocals are ever turned up: the change from one singer to the other happens where it cuts the fewest sung notes. Without the model, Pasom warns you and blends with EQ, and two voices may overlap.

## Roadmap

- [ ] Compare how songs sound when choosing the order
- [ ] Learn the order and transitions from `ratings.jsonl`

## Known limits

- Tested on synthetic songs with known beats. Real recordings are harder, especially finding the first beat of the bar.
- Only beat-matches songs with four beats to the bar.
- Needs audio files you have the right to use. It does not download music, and streaming-app downloads are copy-protected.

## Tests

```bash
uv run ruff check .
uv run pytest -n auto
```

The tests build songs with known beats, mix them and measure the beat alignment.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
