"""Turn a folder of songs into one continuous, beat-matched DJ mix.

    pasom ~/Music/my-set -o mix.mp3

Pipeline:  analyze (signals) -> plan (decisions, JSON) -> render (DSP)

The plan is saved next to the mix. Edit it (order, in/out times, style) and
re-render with:  pasom --plan mix.plan.json -o mix2.mp3

After listening, rate each transition:  pasom --rate mix.plan.json
Ratings go to ratings.jsonl, the training data for a learned planner.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

from .analysis import analyze_cached
from .audio import EXTS
from .planning import check_plan, make_plan, order_songs
from .ratings import rate
from .render import clock, render


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pasom", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="folder of audio files")
    ap.add_argument("-o", "--out", type=Path, default=Path("mix.mp3"))
    ap.add_argument("--keep-order", action="store_true", help="use filename order instead of choosing one")
    ap.add_argument("--max-bars", type=int, default=16, choices=(4, 8, 16), help="longest blend")
    ap.add_argument("--plan", type=Path, help="render a saved or edited plan")
    ap.add_argument("--dry-run", action="store_true", help="write the plan, skip audio")
    ap.add_argument("--rate", type=Path, metavar="PLAN", help="score the transitions of a finished mix")
    ap.add_argument("--ratings", type=Path, default=Path("ratings.jsonl"), help="where scores are saved")
    args = ap.parse_args(argv)
    logging.basicConfig(format="  %(levelname)s: %(message)s")
    for f in (args.plan, args.rate):
        if f and not f.is_file():
            sys.exit(f"Plan not found: {f}")
    if args.rate:
        return rate(args.rate, args.ratings)
    if bool(args.folder) == bool(args.plan):
        sys.exit("Give either a folder of songs or --plan FILE.")

    if args.plan:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
    else:
        if not args.folder.is_dir():
            sys.exit(f"Not a folder: {args.folder}")
        files = sorted(p for p in args.folder.iterdir()
                       if p.suffix.lower() in EXTS and not p.name.startswith(".")
                       and p.resolve() != args.out.resolve())
        songs = []
        for k, p in enumerate(files, 1):
            print(f"  analyzing {k}/{len(files)}: {p.name}", flush=True)
            try:
                songs.append(analyze_cached(p, args.folder / ".pasom-cache"))
            except Exception as e:                  # one bad file shouldn't kill the set
                print(f"    skipped: {e}", file=sys.stderr)
        if len(songs) < 2:
            sys.exit(f"Need at least 2 usable songs, found {len(songs)}.")
        plan = make_plan(songs if args.keep_order else order_songs(songs), args.max_bars)

    try:
        check_plan(plan)
    except (ValueError, KeyError) as e:
        sys.exit(f"Plan problem: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plan_file = args.out.with_suffix(".plan.json")

    def save_plan():
        plan_file.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    save_plan()
    starts = None
    if not args.dry_run:
        try:
            starts, total = render(plan, args.out)
        except (ValueError, RuntimeError) as e:
            sys.exit(f"Render failed: {e}")
        for t, at in zip(plan["transitions"], starts[1:]):
            t["at"] = round(at, 2)                  # where to listen when rating
        save_plan()

    lines = []
    for i, s in enumerate(plan["songs"]):
        cam = f"{s['camelot']}{s['mode']}" if s["camelot"] else "?"
        lines.append(f"{clock(starts[i]) if starts else '-'}  {s['title']}  [{s['bpm']:.0f} BPM, {s['key']} / {cam}]")
        if i < len(plan["transitions"]):
            t = plan["transitions"][i]
            lines.append(f"           -> {t['style']}: {t['why']}")
    text = "\n".join(lines)
    print("\n" + text)
    if starts:
        args.out.with_suffix(".tracklist.txt").write_text(text + "\n", encoding="utf-8")
        print(f"\n{args.out}  ({clock(total)})")

