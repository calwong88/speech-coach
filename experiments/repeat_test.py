"""Experiment: how much does the filler count change when one recording is transcribed again?

Run: python -m experiments.repeat_test <recording name, or the start of one> ...
"""
import sys
from pathlib import Path

from experiments.transcriber_v1 import Transcriber
from speech_coach.metrics import analyze

RECORDINGS = Path("data/recordings")
RUNS = 5
CONFIGS = [
    ("Default", {}),
    ("Temperature 0", {"temperature": 0.0}),
]


def main() -> None:
    wavs = [next(iter(sorted(RECORDINGS.glob(f"{name}*"))), None) for name in sys.argv[1:]]
    if not wavs or None in wavs:
        raise SystemExit("Give the start of one or more recording names, e.g. 2026-12-16_1911")

    transcriber = Transcriber()
    for wav in wavs:
        print(f"\n{wav.name}")
        for label, overrides in CONFIGS:
            results = [analyze(transcriber.transcribe(wav, **overrides)) for _ in range(RUNS)]
            fillers = [m.filler_count for m in results]
            words = [m.word_count for m in results]
            print(f"  {label:14} fillers {fillers}  spread {max(fillers) - min(fillers)}   words {words}")


if __name__ == "__main__":
    main()
