"""Measure the pipeline on a long recording: speed, peak memory, accuracy.

Run each configuration in its own process so peak memory is measured cleanly:

    python scripts/benchmark_long.py samples/long_meeting_en.mp3                    # chunked (default 10 min)
    python scripts/benchmark_long.py samples/long_meeting_en.mp3 --chunk-target 100000  # one pass

Writes the transcript JSON and a metrics JSON to outputs/.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from transcription.config import Settings  # noqa: E402
from transcription.metrics import word_error_rate  # noqa: E402
from transcription.pipeline import transcribe_file  # noqa: E402


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024  # bytes vs KiB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--chunk-target", type=int, default=None, help="seconds per chunk")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    cfg = Settings()
    if args.chunk_target:
        cfg = cfg.model_copy(update={"chunk_target_s": args.chunk_target})
    label = f"chunk{cfg.chunk_target_s}s"

    # Load the model first so its memory is reported separately from the audio work.
    from transcription.engine import get_engine

    get_engine(cfg).model
    model_rss = peak_rss_mb()

    started = time.perf_counter()

    def progress(done: int, total: int, at_s: float) -> None:
        elapsed = time.perf_counter() - started
        print(f"  chunk {done}/{total}  audio done {at_s/60:5.1f} min  elapsed {elapsed:6.1f}s  "
              f"peak RSS {peak_rss_mb():6.0f} MB", flush=True)

    t = transcribe_file(args.audio, cfg, on_progress=progress)

    reference_file = args.audio.with_suffix(".txt")
    wer = word_error_rate(reference_file.read_text(), t.text) if reference_file.exists() else None
    texts = [s.text for s in t.segments]
    metrics = {
        "file": args.audio.name,
        "config": label,
        "audio_min": round(t.duration / 60, 2),
        "chunks": t.meta.chunks,
        "segments": len(t.segments),
        "processing_s": t.meta.processing_time_s,
        "real_time_factor": t.meta.real_time_factor,
        "peak_rss_mb_model_loaded": round(model_rss),
        "peak_rss_mb_total": round(peak_rss_mb()),
        "wer": None if wer is None else round(wer, 4),
        "adjacent_duplicate_segments": sum(a == b for a, b in zip(texts, texts[1:])),
        "out_of_order_segments": sum(a.start > b.start for a, b in zip(t.segments, t.segments[1:])),
        "last_segment_end_s": t.segments[-1].end if t.segments else None,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.audio.stem}.{label}"
    (args.out / f"{stem}.json").write_text(t.model_dump_json(indent=2))
    (args.out / f"{stem}.metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
