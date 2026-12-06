"""Command-line interface.

Examples
--------
    transcribe meeting.mp3                         # JSON to stdout
    transcribe meeting.mp3 -f srt > meeting.srt    # subtitles to stdout
    transcribe *.m4a -f json,srt,txt -o outputs/   # batch, several formats per file
    transcribe call.wav --language en --model medium

Progress and errors go to stderr, results to stdout or files, so the output
can be piped into other tools. Exit code: 0 all files succeeded, 1 at least
one file failed, 2 invalid arguments.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .audio import AudioError
from .config import settings
from .exporters import EXPORTERS, to_json, to_txt
from .models import Transcript

EXTENSIONS = {"json": "json", "srt": "srt", "vtt": "vtt", "txt": "txt"}


def render(t: Transcript, fmt: str, args: argparse.Namespace) -> str:
    if fmt == "json":
        return to_json(t, include_words=not args.no_words) + "\n"
    if fmt == "txt":
        return to_txt(t, timestamps=args.timestamps)
    return EXPORTERS[fmt](t)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe audio/video files into timestamped text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples\n--------\n", 1)[1],
    )
    p.add_argument("inputs", nargs="+", type=Path, help="audio or video files (any format FFmpeg reads)")
    p.add_argument("-f", "--format", default="json",
                   help=f"comma-separated output formats: {', '.join(EXPORTERS)} (default: json)")
    p.add_argument("-o", "--output-dir", type=Path,
                   help="write <name>.<format> files here instead of printing to stdout")
    p.add_argument("--model", default=settings.model_size, help="tiny|base|small|medium|large-v3")
    p.add_argument("--language", default=settings.language, help="e.g. en; default: auto-detect")
    p.add_argument("--device", default=settings.device, help="cpu|cuda|auto")
    p.add_argument("--chunk-minutes", type=float, default=settings.chunk_target_s / 60,
                   help="target chunk length for long audio")
    p.add_argument("--no-words", action="store_true", help="omit per-word timings from JSON")
    p.add_argument("--timestamps", action="store_true", help="prefix each line of txt output with [hh:mm:ss]")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    args = p.parse_args(argv)

    args.formats = [f.strip().lower() for f in args.format.split(",") if f.strip()]
    unknown = [f for f in args.formats if f not in EXPORTERS]
    if unknown:
        p.error(f"unknown format(s): {', '.join(unknown)}; choose from {', '.join(EXPORTERS)}")
    to_stdout = args.output_dir is None
    if to_stdout and (len(args.formats) > 1 or len(args.inputs) > 1):
        p.error("several files or formats need --output-dir")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Third-party libraries log only warnings; this package's progress messages
    # are shown unless --quiet.
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)
    logging.getLogger("transcription").setLevel(logging.WARNING if args.quiet else logging.INFO)

    # Imported here so `transcribe --help` stays instant.
    from .pipeline import transcribe_file

    cfg = settings.model_copy(update={
        "model_size": args.model,
        "language": args.language,
        "device": args.device,
        "chunk_target_s": int(args.chunk_minutes * 60),
    })

    def progress(done: int, total: int, at_s: float) -> None:
        if not args.quiet and total > 1:
            print(f"  chunk {done}/{total} ({at_s / 60:.1f} min done)", file=sys.stderr)

    failures = 0
    for path in args.inputs:
        try:
            t = transcribe_file(path, cfg, on_progress=progress)
        except AudioError as exc:
            failures += 1
            print(f"error: {path}: {exc}", file=sys.stderr)
            continue

        if args.output_dir is None:
            sys.stdout.write(render(t, args.formats[0], args))
            continue
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for fmt in args.formats:
            out = args.output_dir / f"{path.stem}.{EXTENSIONS[fmt]}"
            out.write_text(render(t, fmt, args), encoding="utf-8")
            if not args.quiet:
                print(f"wrote {out}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
