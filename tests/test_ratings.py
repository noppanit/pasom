import json

from pasom.ratings import rate


def test_rating_skips_bad_answers_and_saves_notes(tmp_path):
    features = {"key_distance": 1}
    t = {"style": "blend", "bars": 8, "seconds": 15.0, "a_out": 90.0, "b_in": 1.0, "at": 90, "features": features}
    plan = tmp_path / "mix.plan.json"
    plan.write_text(json.dumps({"songs": [{"title": c} for c in "abcde"], "transitions": [t] * 4}))
    answers = iter(["nine", "4 smooth", "", "2 vocals clash", "q"])
    out = tmp_path / "ratings.jsonl"
    rate(plan, out, ask=lambda _: next(answers))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["score"] for r in rows] == [4, 2]
    assert rows[1]["note"] == "vocals clash"
    assert rows[0]["key_distance"] == 1
