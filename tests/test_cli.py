"""The command line around a mix: re-rendering an edited plan, and errors people can act on."""
import json

import pytest
import soundfile as sf

from pasom import cli


@pytest.fixture
def last_two(mix):
    """A plan cut down to the last two songs, as someone might do by hand."""
    plan = json.loads(mix.plan_file.read_text(encoding="utf-8"))
    return {**plan, "songs": plan["songs"][-2:], "transitions": plan["transitions"][-1:]}


def write(path, plan):
    path.write_text(json.dumps(plan), encoding="utf-8")
    return str(path)


def test_edited_plan_renders(last_two, tmp_path):
    out = tmp_path / "edit.wav"
    cli.main(["--plan", write(tmp_path / "edit.json", last_two), "-o", str(out)])
    a, b = last_two["songs"]
    assert 30 < sf.info(out).duration < a["duration"] + b["duration"]


@pytest.mark.parametrize("edit, message", [
    (lambda p: p["transitions"][0].update(a_out=9999), "runs out of audio"),
    (lambda p: p["transitions"][0].update(style="scratch"), "style must be"),
    (lambda p: p["transitions"].clear(), "need 1 transitions, found 0"),
])
def test_bad_edit_is_explained_before_rendering(last_two, tmp_path, edit, message):
    edit(last_two)
    out = tmp_path / "bad.wav"
    with pytest.raises(SystemExit, match=message):
        cli.main(["--plan", write(tmp_path / "bad.json", last_two), "-o", str(out)])
    assert not out.exists()


def test_missing_input_is_explained(tmp_path):
    with pytest.raises(SystemExit, match="at least 2 usable songs, found 0"):
        cli.main([str(tmp_path)])
    with pytest.raises(SystemExit, match="Plan not found"):
        cli.main(["--rate", str(tmp_path / "nope.json")])
    with pytest.raises(SystemExit, match="Give either"):
        cli.main([])
