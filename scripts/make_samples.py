"""Create speech samples with known reference text (mock data).

Uses the macOS `say` text-to-speech command, then re-encodes the result to
MP3 and M4A with PyAV so the same speech exists in several formats.
Each sample gets a .txt file with its reference transcript.

Usage:  python scripts/make_samples.py [--out samples]
On Linux/Windows, place any speech recordings in samples/ instead.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import av

SAMPLES = {
    "meeting_en": (
        "Samantha",
        [
            "Good morning everyone, and welcome to the weekly product meeting.",
            "First, the mobile release is on track for Friday.",
            "The team fixed the login bug and improved the loading time by thirty percent.",
            "Second, customer support received fewer tickets this week.",
            "Finally, please send your quarterly goals to me before Thursday.",
            "Thank you, that is all for today.",
        ],
    ),
    "support_call_en": (
        "Daniel",
        [
            "Hello, thank you for calling customer support.",
            "I understand that your order number four five seven two has not arrived yet.",
            "I have checked the tracking information and the package is in the local depot.",
            "It should be delivered tomorrow before noon.",
            "Is there anything else I can help you with today?",
        ],
    ),
}

PAUSE_MS = 700  # silence between sentences, so the audio has natural segment boundaries


def transcode(src: Path, dst: Path, codec: str) -> None:
    """Re-encode src to dst with the given audio codec, keeping rate and channels."""
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        in_stream = inp.streams.audio[0]
        rate = in_stream.codec_context.sample_rate
        out_stream = out.add_stream(codec, rate=rate, layout="mono")
        out_stream.codec_context.open()
        resampler = av.AudioResampler(
            format=out_stream.format.name,
            layout="mono",
            rate=rate,
            frame_size=out_stream.codec_context.frame_size or 1024,
        )
        for frame in inp.decode(in_stream):
            for f in resampler.resample(frame):
                out.mux(out_stream.encode(f))
        for f in resampler.resample(None):
            out.mux(out_stream.encode(f))
        out.mux(out_stream.encode(None))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="samples", type=Path)
    args = parser.parse_args()

    if not shutil.which("say"):
        print("The `say` command is macOS-only. Add your own speech files to samples/ instead.")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    for name, (voice, sentences) in SAMPLES.items():
        script = f" [[slnc {PAUSE_MS}]] ".join(sentences)
        aiff = args.out / f"{name}.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), script], check=True)
        (args.out / f"{name}.txt").write_text(" ".join(sentences) + "\n")
        transcode(aiff, args.out / f"{name}.mp3", "libmp3lame")
        transcode(aiff, args.out / f"{name}.m4a", "aac")
        print(f"created {name}.aiff / .mp3 / .m4a / .txt  (voice: {voice})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
