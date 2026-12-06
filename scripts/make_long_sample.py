"""Create a long (default ~35 min) speech recording with a known transcript.

Sentences come from templates filled with a fixed random seed, so every
sentence is different and the output is reproducible. Numbers are avoided so
that word error rate is not distorted by "thirty" vs "30" formatting.

Usage:  python scripts/make_long_sample.py [--minutes 35] [--out samples]
macOS only (uses the `say` text-to-speech command).
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_samples import transcode  # noqa: E402

NAMES = ["Alice", "Brian", "Carmen", "David", "Elena", "Farid", "Grace", "Hassan", "Irene", "James"]
TEAMS = ["design", "finance", "mobile", "backend", "sales", "support", "research", "legal", "data"]
THINGS = [
    "budget report", "release plan", "customer survey", "hiring process", "security review",
    "onboarding guide", "pricing page", "server migration", "marketing campaign", "roadmap",
]
ACTIONS = ["review", "finish", "update", "present", "simplify", "test", "share", "approve"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
ADJ = ["ready", "approved", "translated", "published", "reviewed", "cheaper", "faster"]
PERIOD = ["week", "month", "quarter", "sprint"]
PLACES = ["London", "Toronto", "Berlin", "Madrid", "Singapore", "Chicago", "Dublin"]

TEMPLATES = [
    "The {team} team will {action} the {thing} before {day}.",
    "{name} asked whether the {thing} could be {adj} by the end of the {period}.",
    "According to {name}, the office in {place} is waiting for the {thing}.",
    "The group agreed that {name} and {name2} should {action} the {thing} together.",
    "The main risk for the {thing} is that the {team} team is short of people this {period}.",
    "{name} will travel to {place} on {day} to {action} the {thing} with the client.",
    "Please remember that the {thing} must be {adj} before anyone can {action} it.",
    "The feedback from {place} was positive, but the {team} team wants a {adj} {thing}.",
]


def sentences(minutes: float, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    words_needed = int(minutes * 170)  # `say` speaks roughly 170-180 words per minute
    out, seen, count = [], set(), 0
    while count < words_needed:
        name, name2 = rng.sample(NAMES, 2)
        s = rng.choice(TEMPLATES).format(
            team=rng.choice(TEAMS), thing=rng.choice(THINGS), action=rng.choice(ACTIONS),
            day=rng.choice(DAYS), adj=rng.choice(ADJ), period=rng.choice(PERIOD),
            place=rng.choice(PLACES), name=name, name2=name2,
        )
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        count += len(s.split())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=35)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    args = parser.parse_args()
    if not shutil.which("say"):
        print("macOS `say` not found; use any long speech recording instead.")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    lines = sentences(args.minutes)
    script_file = args.out / "long_meeting_en.script.txt"
    # Pauses of varied length between sentences, like real speech.
    rng = random.Random(1)
    script_file.write_text(" ".join(f"{s} [[slnc {rng.choice([300, 500, 800, 1200])}]]" for s in lines))
    (args.out / "long_meeting_en.txt").write_text(" ".join(lines) + "\n")

    aiff = args.out / "long_meeting_en.aiff"
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), "-f", str(script_file)], check=True)
    transcode(aiff, args.out / "long_meeting_en.mp3", "libmp3lame")
    aiff.unlink()
    script_file.unlink()
    print(f"created long_meeting_en.mp3 and .txt ({len(lines)} sentences)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
