# Pasom

*Pasom (ผสม) is Thai for "mix".*

Turn a folder of songs into one continuous, beat-matched DJ mix, then teach it your style.

Pasom finds the tempo, key and structure of each song, picks an order, lines up the beats, swaps the basslines halfway through each blend and evens out the volume.

## Use it

You need [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg`).

```bash
uv run --script pasom.py ~/Music/my-set -o mix.mp3
```

You get three files:

- `mix.mp3`, the mix
- `mix.tracklist.txt`, when each song starts and why each transition was chosen
- `mix.plan.json`, every decision, which you can edit and render again

```bash
uv run --script pasom.py --plan mix.plan.json -o mix2.mp3
```

Add `--keep-order` to use filename order, `--max-bars 8` for shorter blends, or `--dry-run` to see the plan without rendering.

## Teach it your style

Listen to the mix, then score each transition from 1 to 5:

```bash
uv run --script pasom.py --rate mix.plan.json
```

Scores and notes are added to `ratings.jsonl`. Nothing learns from them yet. They are the training data for the next step.

## How it works

```
songs -> signals -> plan (JSON) -> audio
         librosa    rules today    time-stretch, EQ, limiter
                    a model later
```

The planner never touches audio, so a trained model can replace the rules without changing anything else.

When a song has no steady beat, or two tempos are more than 8% apart, Pasom uses a 6-second crossfade.

## Roadmap

- [ ] Better beats and downbeats with [Beat This!](https://github.com/CPJKU/beat_this)
- [ ] Separate vocals, so two singers never overlap
- [ ] Compare how songs sound when choosing the order
- [ ] Learn the order and transitions from `ratings.jsonl`

## Known limits

- Tested on synthetic songs with known beats. Real recordings are harder, especially finding the first beat of the bar.
- Assumes four beats to the bar.
- Needs audio files you have the right to use. It does not download music, and streaming-app downloads are copy-protected.

## Tests

```bash
uv run --script test_pasom.py
```

It builds test songs, mixes them, measures the beat alignment and prints `ok`.

## License

[MIT](LICENSE)
