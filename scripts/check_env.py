"""Verify that the machine can run the pipeline.

Usage:  python scripts/check_env.py
Exit code 0 = everything required is present, 1 = something is missing.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
# Audio decoding uses PyAV, which bundles the FFmpeg libraries in its wheel.
# The ffmpeg/ffprobe command-line tools are only handy for manual debugging.
OPTIONAL_BINARIES = ["ffmpeg", "ffprobe"]
REQUIRED_PACKAGES = ["faster_whisper", "ctranslate2", "av", "fastapi", "uvicorn", "pydantic_settings"]


def check_python() -> tuple[bool, str]:
    ok = sys.version_info >= MIN_PYTHON
    return ok, f"{sys.version.split()[0]} (need >= {'.'.join(map(str, MIN_PYTHON))})"


def check_binary(name: str) -> tuple[bool, str]:
    path = shutil.which(name)
    if not path:
        return False, "not found on PATH (macOS: brew install ffmpeg | Debian/Ubuntu: apt install ffmpeg)"
    try:
        first_line = subprocess.run(
            [name, "-version"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines()[0]
    except Exception as exc:  # binary exists but cannot run
        return False, f"found at {path} but failed to run: {exc}"
    return True, first_line


def check_package(name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return False, f"import failed: {exc.__class__.__name__}: {exc}"
    return True, getattr(module, "__version__", "installed")


def check_pyav_codecs() -> tuple[bool, str]:
    """Confirm the FFmpeg build inside PyAV can decode the common audio formats."""
    try:
        import av
    except Exception as exc:
        return False, f"PyAV unavailable: {exc}"
    wanted = ["mp3", "aac", "flac", "opus", "vorbis", "pcm_s16le", "alac"]
    missing = []
    for codec in wanted:
        try:
            av.codec.Codec(codec, "r")
        except Exception:
            missing.append(codec)
    if missing:
        return False, f"missing decoders: {', '.join(missing)}"
    lavc = ".".join(map(str, av.library_versions["libavcodec"]))
    return True, f"libavcodec {lavc}; decoders: {', '.join(wanted)}"


def main() -> int:
    checks: list[tuple[str, tuple[bool, str]]] = [("python", check_python())]
    checks += [(p, check_package(p)) for p in REQUIRED_PACKAGES]
    checks.append(("pyav decoders", check_pyav_codecs()))
    optional = [(f"{b} (optional)", check_binary(b)) for b in OPTIONAL_BINARIES]

    width = max(len(name) for name, _ in checks + optional)
    for name, (ok, detail) in checks:
        print(f"[{' OK ' if ok else 'FAIL'}] {name.ljust(width)}  {detail}")
    for name, (ok, detail) in optional:
        print(f"[{' OK ' if ok else 'SKIP'}] {name.ljust(width)}  {detail if ok else 'not installed (not required)'}")

    failed = [name for name, (ok, _) in checks if not ok]
    print()
    if failed:
        print(f"Missing or broken: {', '.join(failed)}")
        return 1
    print("Environment ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
