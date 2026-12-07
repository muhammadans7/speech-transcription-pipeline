# Transcription Pipeline

Audio or video file in, transcript with per-segment (and per-word) timestamps out,
as JSON, SRT, WebVTT or plain text. Usable as a **command-line tool** or an
**HTTP service**, built on open-source components only and runnable fully offline.

```
$ transcribe samples/meeting_en.mp3 -f txt --timestamps
[00:00:00] Good morning everyone, and welcome to the weekly product meeting.
[00:00:04] First, the mobile release is on track for Friday.
[00:00:08] The team fixed the login bug and improved the loading time by 30%.
[00:00:12] Second, customer support received fewer tickets this week.
[00:00:17] Finally, please send your quarterly goals to me before Thursday.
[00:00:21] Thank you, that is all for today.
```

**Contents**
1. [Quick start](#1-quick-start)
2. [Output format](#2-output-format)
3. [Architecture](#3-architecture)
4. [Technology choices](#4-technology-choices)
5. [Q1: How are different audio formats handled?](#5-q1-how-are-different-audio-formats-handled)
6. [Q2: How are long audio files handled?](#6-q2-how-are-long-audio-files-handled)
7. [Quality safeguards](#7-quality-safeguards)
8. [Testing](#8-testing)
9. [Configuration](#9-configuration)
10. [Limitations and production next steps](#10-limitations-and-production-next-steps)
11. [System design: running it as a service at scale](#11-system-design-running-it-as-a-service-at-scale)

---

## 1. Quick start

**Requirements:** Python 3.10+. No system FFmpeg needed (see [Q1](#5-q1-how-are-different-audio-formats-handled)).
The speech model (~1 GB for `small`) downloads automatically on first use and is cached.

```bash
git clone https://github.com/muhammadans7/speech-transcription-pipeline.git
cd speech-transcription-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/check_env.py          # verifies Python, packages and decoders
```

### Command line

```bash
transcribe meeting.mp3                          # JSON to stdout
transcribe meeting.mp3 -f srt > meeting.srt     # subtitles
transcribe *.m4a -f json,srt,txt -o outputs/    # batch, several formats per file
transcribe interview.wav --language en --model medium
```

Progress and errors go to stderr, results to stdout, so output can be piped.
Exit codes: `0` success, `1` at least one file failed (the rest of a batch still runs), `2` bad arguments.

### HTTP service

```bash
uvicorn transcription.api:app --port 8000       # interactive docs: http://localhost:8000/docs
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and model info |
| `POST` | `/transcribe?format=json\|srt\|vtt\|txt` | Upload a file, receive the transcript in the same request (up to 15 min of audio) |
| `POST` | `/jobs` | Upload a file of any length, receive a job id immediately (`202`) |
| `GET` | `/jobs/{id}` | Status and progress (`queued` / `running` / `done` / `failed`, chunks done, 0..1 progress) |
| `GET` | `/jobs/{id}/result?format=…` | The transcript once the job is done |

```bash
curl -F file=@meeting.mp3 "localhost:8000/transcribe?format=srt"

curl -F file=@all_hands_2h.mp3 localhost:8000/jobs          # -> {"id": "3f2c…", "status": "queued", …}
curl localhost:8000/jobs/3f2c…                               # -> {"status": "running", "progress": 0.42, …}
curl "localhost:8000/jobs/3f2c…/result?format=vtt"
```

Errors are JSON with a matching status code: `404` missing file, `413` too large / too long,
`415` not decodable audio, `409` job result requested before the job finished.

### Docker

> The Dockerfile has not been build-tested yet (the development machine's Docker could not
> pull base images through its proxy). The virtual-environment setup above is the verified path.

```bash
docker build -t transcription .                 # model is baked into the image
docker run -p 8000:8000 transcription           # API
docker run -v "$PWD/samples:/data" transcription transcribe /data/meeting_en.mp3 -f srt
```

### Sample data

```bash
python scripts/make_samples.py         # short speech clips (AIFF/MP3/M4A) + reference text (macOS `say`)
python scripts/make_long_sample.py     # ~36 min recording + reference text
python scripts/benchmark_long.py samples/long_meeting_en.mp3
```

The samples are synthetic speech generated with macOS text-to-speech, so the exact
reference transcript is known and accuracy can be measured. On other systems any
speech recording can be placed in `samples/`.

---

## 2. Output format

The JSON schema is defined once with Pydantic ([models.py](src/transcription/models.py)) and shared by
the CLI, the API responses and the generated OpenAPI docs.

```json
{
  "language": "en",
  "language_probability": 0.996,
  "duration": 23.839,
  "text": "Good morning everyone, and welcome to the weekly product meeting. First, …",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.26,
      "text": "Good morning everyone, and welcome to the weekly product meeting.",
      "confidence": 0.872,
      "no_speech_prob": 0.011,
      "words": [
        {"start": 0.0, "end": 0.14, "text": " Good", "probability": 0.925},
        {"start": 0.14, "end": 0.42, "text": " morning", "probability": 0.871}
      ]
    }
  ],
  "meta": {
    "source_file": "meeting_en.mp3", "source_container": "mp3", "source_codec": "mp3float",
    "source_sample_rate": 22050, "source_channels": 1,
    "model": "faster-whisper/small", "device": "cpu", "compute_type": "int8",
    "chunks": 1, "processing_time_s": 7.93, "real_time_factor": 0.333
  }
}
```
(Real output of `transcribe samples/meeting_en.mp3`, shortened to one segment and two words. The
first file in a process also pays for loading the model; the benchmark below shows steady-state speed.)

* **Timestamps** are seconds from the start of the file, always increasing, clamped to the audio length.
* **`confidence`** = `exp(average token log-probability)`, 0..1. Low values flag segments worth a human check.
* **`words`** give per-word timing (omit with `--no-words` / `include_words=false`).
* **`meta`** records what was processed and how (reproducibility and monitoring).
* **SRT / VTT** cues follow common subtitle guidelines (≤ 2 lines × 42 characters, ≤ 7 s on screen);
  long segments are split at word boundaries, preferring punctuation.

---

## 3. Architecture

```
          ┌───────────┐   ┌──────────────┐   ┌───────────────────┐   ┌──────────────┐
file ───► │ check &   │──►│ normalize    │──►│ plan chunks at    │──►│ transcribe   │
(any fmt) │ probe     │   │ 16 kHz mono  │   │ silences (VAD)    │   │ chunk by     │
          │ size, type│   │ 16-bit WAV   │   │ + overlap         │   │ chunk        │
          └───────────┘   └──────────────┘   └───────────────────┘   └──────┬───────┘
                                                                            │
     JSON / SRT / VTT / TXT ◄── clean up ◄── merge: shift timestamps, ◄─────┘
                                (hallucinations,  keep words owned by each chunk,
                                 repeats)          drop duplicates
```

| Module | Responsibility |
|---|---|
| [audio.py](src/transcription/audio.py) | Validate, probe and normalize any input to one canonical format |
| [chunker.py](src/transcription/chunker.py) | Choose cut points at silences, merge chunk results without gaps or duplicates |
| [engine.py](src/transcription/engine.py) | Speech-to-text behind a small `SpeechEngine` interface (faster-whisper implementation) |
| [pipeline.py](src/transcription/pipeline.py) | Orchestrates the steps above; reports progress per chunk |
| [postprocess.py](src/transcription/postprocess.py) | Text cleanup, hallucination and repetition-loop removal |
| [exporters.py](src/transcription/exporters.py) | JSON, SRT, VTT, TXT |
| [cli.py](src/transcription/cli.py) / [api.py](src/transcription/api.py) | Thin interfaces over the same `transcribe_file` function |
| [config.py](src/transcription/config.py) | All tunables in one place, overridable with `STT_*` environment variables |

The pipeline depends only on the `SpeechEngine` protocol, not on faster-whisper. Replacing the
engine (a cloud API, whisper.cpp, a fine-tuned model) means writing one class with a
`transcribe(audio, language)` method. The tests use exactly this to run without a model.

---

## 4. Technology choices

None of these is "best" in general; each is the best fit for the constraints of this task:
open-source, reproducible by a reviewer on an ordinary laptop, and focused on engineering.

| Choice | Alternatives considered | Reason |
|---|---|---|
| **faster-whisper** (Whisper on CTranslate2) | openai-whisper; cloud APIs (Deepgram, AssemblyAI, OpenAI); Vosk; WhisperX | Same model weights and accuracy as OpenAI Whisper, up to 4× faster with lower memory (per the project's published benchmarks); int8 runs well on CPU; free and offline; segment and word timestamps and Silero VAD built in. Cloud APIs need keys, cost money and send audio to a third party. Vosk is lighter but less accurate. WhisperX (speaker labels, sharper word alignment) is a natural upgrade but heavy for this scope. |
| **PyAV** (FFmpeg libraries as a Python package) | `ffmpeg`/`ffprobe` command-line tools; soundfile; pydub | Same decoders as FFmpeg, installed by `pip` with no system dependency. Errors arrive as Python exceptions instead of parsed stderr. soundfile cannot read MP3/AAC/M4A; pydub shells out to the ffmpeg binary anyway. |
| **FastAPI** | Flask, Django | Request validation and an interactive `/docs` page generated from the same Pydantic models used for output; first-class file uploads; async request handling so status requests stay responsive while a CPU-bound transcription runs in a worker thread. |
| **Python** | Node, Go | All mature speech and audio libraries are Python-first. |

---

## 5. Q1: How are different audio formats handled?

**Decision: normalize every input to one canonical format at the edge of the pipeline,
then let nothing downstream care about formats.**

The canonical format is **16 kHz, mono, 16-bit PCM WAV**, which is exactly what Whisper models
consume. Decoding and resampling use PyAV, the Python binding to the FFmpeg libraries, so any
container and codec FFmpeg supports is accepted. The formats in the table below are verified by
tests; the bundled FFmpeg build also includes decoders for WMA, AMR (phone recordings),
μ-law telephony audio, and MKV/WebM containers, which were not part of the test set.
**Supporting a new format requires no code.**

**The file's content decides the format, not its extension.** FFmpeg probes the actual bytes, so an
MP3 stream saved as `.wav` decodes correctly, and a text file renamed to `.mp3` is rejected.

**Validation runs cheapest-first**, so bad input fails fast and costs little:

| Order | Check | Cost | Failure |
|---|---|---|---|
| 1 | File exists and is non-empty | `stat` only | 404 / 400 |
| 2 | Size under the limit (default 500 MB). For uploads, enforced **while streaming**, not from the client's `Content-Length` | `stat` only | 413 |
| 3 | Container readable and contains an audio stream | header read | 415 |
| 4 | Declared duration under the limit (default 4 h) | header read | 413 |
| 5 | Decoded duration under the limit, because headers can be missing or wrong | during decode | 413 |

**Conversion streams frame by frame to a temporary WAV on disk**, so memory does not grow with
file length. The temporary file is always removed afterwards (context manager), even on error.

**Formats verified by tests** ([test_audio.py](tests/test_audio.py)), all converted to 16 kHz mono with duration preserved:

| Input | Notes |
|---|---|
| WAV 44.1 kHz stereo, WAV 8 kHz mono | studio and telephone quality |
| MP3 44.1 kHz stereo | |
| M4A (AAC) 48 kHz | phone voice memos |
| FLAC 22 kHz | lossless |
| OGG / Opus 48 kHz | VoIP, WhatsApp, browsers |
| AIFF | Apple |
| MP3 data inside a `.wav` file | misleading extension |
| MP4 video with AAC audio | audio track extracted |
| Truncated MP3 (half the file) | the decodable part is transcribed; no crash |
| Video without audio, text file renamed `.mp3`, empty file, missing file, over size, over duration | rejected with a clear error and status code |

**Trade-offs considered**

* *Why convert to a file instead of passing the original to the model?* One code path for every
  format, one place to enforce limits, and chunking can read any window of a plain WAV with a
  cheap seek. Cost: a temporary file of 1.9 MB per minute of audio (≈ 460 MB for the 4 h maximum).
* *Why downmix to mono?* The model uses one channel. A stereo call with each speaker on a separate
  channel could instead be transcribed per channel to get speaker separation for free; noted as an extension.
* *AAC and MP3 encoders add ~20–100 ms of silence at the start.* Harmless, and visible in
  the tests as durations of 3.02 s instead of 3.00 s.

---

## 6. Q2: How are long audio files handled?

**Decision: split long audio into ~10 minute chunks at natural pauses, transcribe chunk by chunk
with a little overlap, then merge the results onto one timeline with word-level de-duplication.
For the HTTP service, long files go through an asynchronous job API instead of one long request.**

### Why chunk at all?

faster-whisper already walks through audio in 30-second windows, so a long file *can* be passed
in a single call. Chunking on top of that adds properties a single call lacks:

| Property | Single call | Chunked |
|---|---|---|
| Audio held in memory | whole file (4 h ≈ 920 MB as float32) | one chunk (10 min ≈ 38 MB) |
| Progress reporting | none until the end | after every chunk |
| Unit for retry, resume, or parallel workers | whole file | one chunk |
| One decoding failure (e.g. a repetition loop) can spread | through the rest of the file | stops at the chunk boundary |

### Where to cut

Cutting every N seconds would split words. For each cut, the chunker reads only the **30 s before
the 10-minute mark** from disk, runs **Silero VAD** (voice activity detection) on that window, and
cuts in the **middle of the longest pause**. If the window has no pause (music, noise, a fast
talker), it falls back to the **quietest 100 ms**. The final chunk absorbs any remainder shorter
than 10.5 min, so there is never a tiny last chunk.

### Overlap and merging

Each chunk is decoded with **2 s of extra audio on both sides**, so a word that sits right on a
cut is heard whole by at least one chunk. The overlap means neighbouring chunks may both
transcribe the same few words, so merging needs care:

1. **Shift** every timestamp by the chunk's start time onto the file timeline.
2. **Keep each word only in the chunk that owns it.** Each chunk owns the range between its two
   cuts; a word belongs to the chunk containing its midpoint (word timestamps). This trims stray
   words picked up from the overlap. A test reproduces a real case: a chunk returned
   *"Friday. The team fixed … 30%. Second."*, where "Friday." and "Second." came from the
   overlap; merging keeps exactly *"The team fixed … 30%."*.
3. **Drop remaining duplicates:** a segment that overlaps the previous one in time and says
   nearly the same thing, or repeats it immediately with an implausible duration
   (< 0.1 s per word). The second rule came from the benchmark below, where the decoder emitted
   "month." twice, the second copy lasting 60 ms. A genuine repeat ("Thank you. Thank you.") has
   normal duration and is kept.
4. **Lock the language** after the first chunk, so a long English recording cannot switch to
   another language on one noisy or quiet chunk.

### Measured on a 36-minute recording

`scripts/benchmark_long.py` on `samples/long_meeting_en.mp3` (35.7 min, 428 different sentences,
known reference), `small` model, int8, CPU only (Intel i9-9880H, 2019 MacBook Pro):

| | Chunked (default: 4 chunks of ~10 min) | Single pass (whole file at once) |
|---|---|---|
| Processing time | **302 s** (5.0 min) | 331 s (5.5 min) |
| Speed | **7.1× faster than real time** | 6.5× faster than real time |
| Peak memory | **1,588 MB** | **3,698 MB** |
| Memory growth after the first chunk | 1,564 → 1,588 MB (flat) | n/a |
| Word error rate (5,955 reference words) | 1.48% | 1.21% |
| Duplicated segments / out-of-order segments | 0 / 0 | 0 / 0 |
| Last timestamp vs audio length | 2143.2 s of 2143.8 s | 2143.2 s of 2143.8 s |

The script writes `*.metrics.json` and the full transcript for each run to `outputs/`.

**Reading the numbers**

* **Memory is the clear win:** chunking needs less than half the peak memory, and it stays flat
  as the file grows; a single pass grows with file length. For the 4-hour limit this is the
  difference between a predictable worker size and an out-of-memory crash.
* **Speed is the same** within run-to-run variation (an earlier chunked run took 340 s). The chunk
  bookkeeping (cut search, merging) costs well under a second.
* **Accuracy is effectively the same.** The chunked run made 8 more errors out of 5,955 words.
  Comparing the errors of both runs word by word: only **1** of the errors unique to the chunked
  run lies at a cut (an extra "please" 0.4 s after the cut at 591.2 s); the rest are spread through
  the file, and the single-pass run has 8 errors of its own that the chunked run does not. The gap
  is mostly ordinary decoding variation, not damage from cutting.
* **The duplicate check found a real defect.** The first chunked run produced one duplicated
  segment ("month." twice, the second lasting 60 ms) at a decoder window seam, not at a chunk cut.
  The rule for implausibly short repeats (step 3 above) was added and the re-run shows 0 duplicates.

**Same job through the HTTP API** (`POST /jobs`, 36 min file): status went 0% → 28% → 54% → 82% →
100% over 337 s, and `/health` kept answering in 1–8 ms throughout, confirming the server stays
responsive while a long transcription runs. The same file sent to `POST /transcribe` was refused
immediately with `413` and a message pointing to `/jobs`.

### HTTP: long files do not fit in one request

Proxies and load balancers typically cut requests after 30–120 s, and a 2-hour recording takes
far longer than that to transcribe. So:

* `POST /transcribe` accepts up to **15 min** of audio (configurable) and returns the result directly.
  Longer files get a `413` that points to the job API.
* `POST /jobs` stores the upload, returns a job id at once (`202 Accepted`), and processes it in the
  background. `GET /jobs/{id}` reports status and progress per chunk; `GET /jobs/{id}/result`
  returns the transcript in any format.
* Transcription is CPU-bound, so it runs in a worker thread (the server keeps answering status
  requests) and a semaphore limits how many run at once.

### What changes at production scale

The structure stays the same; the in-process pieces become distributed:

* **Job store and queue:** in-memory dict → Redis / SQS / Postgres with workers (Celery, RQ, or a
  cloud queue). The endpoints are unchanged.
* **Uploads and results:** temp directory → object storage (S3/GCS), with pre-signed upload URLs
  so large files bypass the API server.
* **Parallelism:** chunks are independent, so one long file can be spread over several workers and
  merged with the same logic, cutting wall-clock time roughly by the worker count.
* **Resume:** with per-chunk results persisted, a crashed job restarts from its last finished chunk.
* **GPU:** `STT_DEVICE=cuda STT_COMPUTE_TYPE=float16` typically makes processing an order of
  magnitude faster than CPU, which changes the cost per audio hour more than any other setting.
  (Not measured here: the benchmark machine has no CUDA GPU.)

---

## 7. Quality safeguards

Whisper-family models have known failure modes; each has a targeted, conservative safeguard:

| Problem | Safeguard |
|---|---|
| Invented stock phrases on silence or noise ("Thank you for watching.") | VAD skips silence before decoding; a known stock phrase is dropped **only if the model was also unsure** (no-speech probability ≥ 0.5 or confidence ≤ 0.5), since a speaker may truly say it |
| Repetition loops ("the the the the the …") | A word or phrase repeated 4+ times in a row collapses to one; natural repetition ("no, no, no") is kept. `condition_on_previous_text=False` prevents one bad segment from steering later ones |
| Timestamps slightly past the end of the audio | Clamped to `[0, duration]` |
| Language detection flipping in long audio | Detected once on the first chunk, then fixed |
| Untrustworthy segments | Every segment carries `confidence` and `no_speech_prob` so downstream systems can flag or route them |
| Spacing artefacts (`"word ,"`) | Normalized (`"word,"`), without touching numbers such as `1,000` |

---

## 8. Testing

```bash
pytest                  # everything, including real-model tests (~35 s)
pytest -m "not slow"    # fast suite, no model needed (~4 s)
```

**78 tests, all passing** (72 fast + 6 with the real model, ~35 s in total on the benchmark machine):

| File | Tests | Covers |
|---|---|---|
| [test_audio.py](tests/test_audio.py) | 17 | 9 input formats, video audio tracks, wrong extensions, corrupt/truncated/empty/missing files, size and duration limits |
| [test_chunker.py](tests/test_chunker.py) | 13 | cut planning (3-hour file), cuts inside real pauses, timestamp shifting, word-level trimming, duplicate removal, chunk-by-chunk processing |
| [test_api.py](tests/test_api.py) | 12 | every endpoint and format, error codes, upload limits, job lifecycle and failures |
| [test_exporters.py](tests/test_exporters.py) | 11 | SRT/VTT/TXT/JSON structure, timestamp rounding, subtitle splitting limits |
| [test_postprocess.py](tests/test_postprocess.py) | 10 | text cleanup, repetition loops, hallucination filtering |
| [test_cli.py](tests/test_cli.py) | 7 | output to stdout and files, batch with a failing file, exit codes |
| [test_pipeline.py](tests/test_pipeline.py) | 3 | engine input format, segment cleanup, windowed WAV reads |
| [test_transcribe_real.py](tests/test_transcribe_real.py) | 5 | real model: WER < 15% on MP3/M4A/AIFF, timestamps, forced chunking |

Two test cases reproduce defects found while building this: the overlap words
("Friday. … Second.") and the 60 ms duplicate ("month.").

* **Fast tests** use a fake engine that satisfies the `SpeechEngine` interface, so pipeline, chunking,
  merging, exporters, CLI and API are tested without downloading a model.
* **Test audio is generated at test time** with PyAV (tones in many formats), so the repository
  contains no binary fixtures and the tests run on any OS.
* **Real-model tests** transcribe the speech samples and assert word error rate < 15%, ordered
  timestamps covering the whole clip, and that forcing 8-second chunks on real speech still gives
  the reference transcript with no duplicated segments.

---

## 9. Configuration

All settings live in [config.py](src/transcription/config.py) and can be overridden with environment
variables (prefix `STT_`) or a `.env` file (see [.env.example](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `STT_MODEL_SIZE` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`: accuracy vs speed |
| `STT_DEVICE` / `STT_COMPUTE_TYPE` | `cpu` / `int8` | `cuda` / `float16` on a GPU |
| `STT_LANGUAGE` | auto | Force a language, e.g. `en` |
| `STT_BEAM_SIZE` | `5` | `1` = greedy decoding, faster |
| `STT_VAD_FILTER` | `true` | Skip silence before decoding |
| `STT_WORD_TIMESTAMPS` | `true` | Per-word timing (needed for word-level merging and subtitle splitting) |
| `STT_MAX_FILE_MB` / `STT_MAX_DURATION_S` | `500` / `14400` | Input limits |
| `STT_CHUNK_TARGET_S` / `STT_CHUNK_SEARCH_S` / `STT_CHUNK_OVERLAP_S` | `600` / `30` / `2.0` | Long-audio chunking |
| `STT_MAX_CONCURRENT_JOBS` | `1` | Transcriptions running at once in the API |
| `STT_SYNC_MAX_DURATION_S` | `900` | Longest audio accepted by `POST /transcribe` |

---

## 10. Limitations and production next steps

* **Speaker labels (diarization)** are not included: e.g. pyannote.audio or WhisperX would add
  "who spoke when" on top of the existing word timestamps.
* **Accuracy was measured on synthetic speech**, which is cleaner than real recordings. A real
  evaluation set (accents, crosstalk, background noise, domain vocabulary) would be needed to pick
  the model size for production; `scripts/benchmark_long.py` already computes WER for any file
  with a reference `.txt`.
* **Occasionally a whole sentence is skipped.** In one benchmark run, a 9-word sentence at 2:21
  was missing from the output (the other run of the same file kept it). This is a known
  Whisper behaviour around pauses. A production safeguard would compare speech detected by VAD
  against transcribed word timings and re-decode any stretch of speech that has no words.
* **Domain vocabulary** (product names, jargon) can be improved with Whisper's `initial_prompt`
  or a post-correction dictionary.
* **Real-time / streaming** transcription would need a different design (incremental decoding over
  a live audio stream) rather than file-based chunking.
* **Observability:** the `meta` block (processing time, real-time factor, chunks) is ready to be
  exported as metrics; production would add structured logs and request tracing.
* **Security:** uploads are size-limited and never executed; production would add authentication,
  rate limiting and retention policies for audio, which is often personal data.

---

## 11. System design: running it as a service at scale

Part 2 of the task asks for design thoughts only, so nothing below is implemented. Each point
notes what the current code already does on a single machine; the design keeps the same
structure and moves the in-process parts to shared infrastructure.

```
 client ──► API servers ──► PostgreSQL (jobs, chunk progress)
   │        (stateless)  └─► queue ──► workers (CPU/GPU) ──► object storage
   │                                     run transcribe_file  (audio, transcripts)
   └── pre-signed upload ────────────────────────────────────►┘
        (large files bypass the API)        webhook / polling ◄── job done
```

### How would concurrent uploads be handled?

Receiving a file is cheap network I/O; transcribing it is expensive CPU/GPU work (about 1 minute
of compute per 7 minutes of audio on CPU here). The two are kept apart:

* **API servers only accept uploads and create jobs**, never transcribe. They are stateless and
  async, so many uploads run in parallel and more servers can be added behind a load balancer.
* **Large files bypass the API:** the client gets a pre-signed URL and uploads straight to object
  storage, with multipart upload so a broken connection can resume.
* **Cheap checks first:** size, audio track and duration are checked before a job is queued, so
  bad files never take a worker (the same order as `audio.py`).
* **A queue absorbs bursts:** a fixed pool of workers takes one job each; a burst of uploads waits
  in the queue instead of overloading machines. Workers scale with queue length, and chunks of one
  long file can run on different workers.
* **Fairness and protection:** per-customer rate limits and concurrency caps, separate queues for
  short and long files (one 4-hour recording must not block many 30-second clips), an
  `Idempotency-Key` header plus a content hash so a repeated upload reuses the existing job, and
  `429 Retry-After` when the queue is full.

*Today:* uploads stream to disk in 1 MB pieces with the size limit enforced during the upload,
long files go to a background job (`202` + job id), and a semaphore limits concurrent
transcriptions.

### How would audio and transcripts be stored?

| Data | Store | Notes |
|---|---|---|
| Audio (large, binary, never changes) | Object storage (S3/GCS), private, encrypted | `audio/{customer}/{job_id}/original.mp3`, plus the normalized 16 kHz WAV so a retry skips decoding. Audio is often personal data: a lifecycle rule deletes it after a retention period (e.g. 30 days) or on request. |
| Transcripts | Object storage, one JSON per version | `transcripts/{job_id}/v1.json` with segments, words, confidence and model info. SRT/VTT/TXT are generated from the JSON on request (milliseconds), not stored. A re-run with a better model becomes a new version. |
| Job metadata | PostgreSQL | `jobs` (id, customer, status, attempts, file location, content hash, duration, model, times, error) and `chunks` (job, index, status, attempts, result location), which make resuming possible. |
| Search (if needed) | PostgreSQL full-text search or OpenSearch | Transcript text only. |

Audio does not go into the database: it is too large and too expensive to store there.

*Today:* jobs live in memory with a 1-hour expiry and uploads are deleted right after processing.
That is fine for a single process, but jobs are lost on restart, which the database fixes.

### How are failed transcriptions retried or recovered?

* **Permanent vs temporary failures.** A corrupt, non-audio or too-long file fails on every
  attempt, so it fails at once with a clear reason (the typed `AudioError` subclasses with
  400/404/413/415 already exist). A worker crash, out-of-memory error, GPU error, storage timeout
  or deploy restart is temporary and retried.
* **Nothing silently lost.** The queue gives a job to a worker with a time lease renewed by a
  heartbeat; if the worker dies, the lease expires and another worker takes the job.
* **Backoff and a limit.** Retries wait longer each time, with jitter (e.g. 30 s, 2 min, 10 min),
  up to 3 attempts. Then the job goes to a dead-letter queue, its status becomes `failed` with
  the error, an alert fires, and it can be replayed once the cause is fixed.
* **Safe to repeat.** Results go to fixed locations and status changes are conditional, so a job
  processed twice still ends up correct.
* **Resume per chunk.** Each finished chunk is saved, so a 3-hour file that fails at 2 h 50 min
  resumes from its last finished chunk. The merge (timestamp shift, ownership by word, duplicate
  removal) gives the same result whether chunks ran in one go or across retries.
* **Fallbacks.** After out-of-memory, retry with smaller chunks; if the GPU fails, use a CPU
  worker; where VAD detects speech but no words came back, re-decode just that stretch.
* **Watchdog and visibility.** Jobs stuck in `running` far longer than the real-time factor
  predicts are reset. Clients see `queued / running / retrying / failed (reason) / done`, and
  metrics track failure rate, retries and dead-letter size.

*Today:* any failure is caught and recorded on the job; `GET /jobs/{id}` shows `failed` and the
reason.

### How would it be exposed as an API?

A versioned REST API (`/v1`) with the same two modes the code already has:

| Endpoint | Purpose |
|---|---|
| `POST /v1/transcriptions` | Short audio (up to 15 min): transcript in the same response |
| `POST /v1/uploads` | Returns a pre-signed URL for a direct upload to storage |
| `POST /v1/jobs` | File reference + options (language, model, formats, `webhook_url`) → `202` + job id |
| `GET /v1/jobs/{id}` | Status and progress (e.g. chunk 3 of 6, 50%) |
| `GET /v1/jobs/{id}/transcript?format=json\|srt\|vtt\|txt` | The result |
| `DELETE /v1/jobs/{id}` | Cancel, or delete the audio and transcript |

Around it: a signed (HMAC) webhook when a job finishes, so polling is optional; API keys or OAuth2
tokens; per-key rate limits and quotas; `Idempotency-Key` for safe retries; one JSON error format
(`{"error", "detail"}` with 400/404/409/413/415/429); OpenAPI docs and an interactive `/docs` page
generated by FastAPI (client SDKs can be generated from it); health and readiness checks for the
load balancer. Live captions would be a separate WebSocket endpoint returning partial results,
since streaming needs a different design than file-based jobs.
