"""Taste: score transitions, and keep the scores as training data."""

import json
import time


def clock(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def rate(plan_file, ratings_file, ask=input):
    """Ask for a 1-5 score per transition and append them as JSON lines."""
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    S, saved = plan["songs"], 0
    print(
        "Score each transition 1 (bad) to 5 (great), then an optional note, "
        "like '2 vocals clash'.\nEnter skips, q quits.\n"
    )
    for i, t in enumerate(plan["transitions"]):
        at = clock(t["at"]) if "at" in t else "?"
        while True:
            try:
                raw = ask(f"{at}  {S[i]['title']} -> {S[i + 1]['title']}: ").strip()
            except (EOFError, KeyboardInterrupt):
                raw = "q"
            score, _, note = raw.partition(" ")
            if raw == "" or raw.lower() == "q" or score in {"1", "2", "3", "4", "5"}:
                break
            print("  Start with a number from 1 to 5.")
        if raw.lower() == "q":
            break
        if not raw:
            continue
        row = {
            "score": int(score),
            "note": note.strip(),
            "from": S[i]["title"],
            "to": S[i + 1]["title"],
            "style": t["style"],
            "bars": t["bars"],
            "seconds": round(t["seconds"], 2),
            "a_out": t["a_out"],
            "b_in": t["b_in"],
            **t.get("features", {}),
            "mix": plan_file.name,
            "rated_at": int(time.time()),
        }
        with ratings_file.open("a", encoding="utf-8") as f:  # saved as you go
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved += 1
    print(f"\nSaved {saved} rating{'s' * (saved != 1)} to {ratings_file}")
