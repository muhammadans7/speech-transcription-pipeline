"""CLI tests with a fake engine (no model load)."""

from __future__ import annotations

import json

import pytest

from audio_factory import make_audio
from test_api import FakeEngine
from transcription import cli, pipeline


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    monkeypatch.setattr(pipeline, "get_engine", lambda cfg=None: FakeEngine())


@pytest.fixture
def wav(tmp_path):
    return make_audio(tmp_path / "talk.wav", "pcm_s16le", 16_000, 1, 2.0)


def test_json_to_stdout(wav, capsys):
    assert cli.main([str(wav), "-q"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["text"] == "Hello there. General greeting."


def test_srt_to_stdout(wav, capsys):
    assert cli.main([str(wav), "-f", "srt", "-q"]) == 0
    assert capsys.readouterr().out.startswith("1\n00:00:00,000 --> 00:00:01,000\nHello there.")


def test_several_formats_written_to_directory(wav, tmp_path):
    out_dir = tmp_path / "out"
    assert cli.main([str(wav), "-f", "json,srt,vtt,txt", "-o", str(out_dir), "-q"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "talk.json", "talk.srt", "talk.txt", "talk.vtt"
    ]


def test_bad_file_fails_but_batch_continues(wav, tmp_path, capsys):
    bad = tmp_path / "broken.mp3"
    bad.write_text("not audio " * 50)
    out_dir = tmp_path / "out"

    assert cli.main([str(bad), str(wav), "-o", str(out_dir), "-q"]) == 1
    assert "error:" in capsys.readouterr().err
    assert (out_dir / "talk.json").exists(), "good file still processed"


@pytest.mark.parametrize(
    "argv",
    [["x.wav", "-f", "docx"], ["a.wav", "b.wav"], ["a.wav", "-f", "json,srt"]],
)
def test_invalid_arguments_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
