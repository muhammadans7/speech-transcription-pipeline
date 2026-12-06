"""HTTP API tests with a fake engine (no model load)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from audio_factory import make_audio
from transcription import api, pipeline
from transcription.config import settings
from transcription.engine import EngineResult, EngineSegment


class FakeEngine:
    name = "fake"
    model = object()  # what the app touches at startup to preload

    def transcribe(self, audio, language=None):
        seconds = len(audio) / 16_000
        return EngineResult(
            language or "en",
            0.97,
            [EngineSegment(0.0, seconds / 2, " Hello there.", -0.1, 0.01),
             EngineSegment(seconds / 2, seconds, " General greeting.", -0.2, 0.01)],
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(pipeline, "get_engine", lambda cfg=None: FakeEngine())
    monkeypatch.setattr(api, "get_engine", lambda cfg=None: FakeEngine())
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def mp3(tmp_path):
    return make_audio(tmp_path / "clip.mp3", "libmp3lame", 44_100, 2, 3.0)


def upload(path):
    return {"file": (path.name, path.read_bytes(), "audio/mpeg")}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model"] == settings.model_size


def test_transcribe_json(client, mp3):
    r = client.post("/transcribe", files=upload(mp3))
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Hello there. General greeting."
    assert [s["start"] for s in body["segments"]] == [0.0, 1.5]
    assert body["meta"]["source_codec"].startswith("mp3")


@pytest.mark.parametrize(
    "fmt,media,start",
    [("srt", "application/x-subrip", "1\n00:00:00,000 --> "),
     ("vtt", "text/vtt", "WEBVTT\n\n00:00:00.000 --> "),
     ("txt", "text/plain", "Hello there. General greeting.")],
)
def test_transcribe_other_formats(client, mp3, fmt, media, start):
    r = client.post(f"/transcribe?format={fmt}", files=upload(mp3))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith(media)
    assert r.text.startswith(start)


def test_language_is_passed_through(client, mp3):
    assert client.post("/transcribe?language=de", files=upload(mp3)).json()["language"] == "de"


def test_not_audio_is_415(client, tmp_path):
    fake = tmp_path / "notes.mp3"
    fake.write_text("not audio " * 100)
    r = client.post("/transcribe", files=upload(fake))
    assert r.status_code == 415
    assert r.json()["error"] == "UnsupportedAudioError"


def test_upload_size_limit_is_413(client, mp3, monkeypatch):
    monkeypatch.setattr(settings, "max_file_mb", 0)
    r = client.post("/transcribe", files=upload(mp3))
    assert r.status_code == 413 and r.json()["error"] == "AudioTooLargeError"


def test_long_audio_is_redirected_to_jobs(client, mp3, monkeypatch):
    monkeypatch.setattr(settings, "sync_max_duration_s", 1)
    r = client.post("/transcribe", files=upload(mp3))
    assert r.status_code == 413
    assert "POST /jobs" in r.json()["detail"]


def test_job_lifecycle(client, mp3):
    r = client.post("/jobs", files=upload(mp3))
    assert r.status_code == 202
    job_id = r.json()["id"]

    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job
    assert job["progress"] == 1.0 and job["chunks_done"] == job["chunks_total"] == 1

    srt = client.get(f"/jobs/{job_id}/result?format=srt")
    assert srt.status_code == 200 and "Hello there." in srt.text


def test_failed_job_reports_error(client, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_text("garbage " * 100)
    job_id = client.post("/jobs", files=upload(bad)).json()["id"]
    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "failed" and job["error"]
    assert client.get(f"/jobs/{job_id}/result").status_code == 409


def test_unknown_job_is_404(client):
    assert client.get("/jobs/does-not-exist").status_code == 404
