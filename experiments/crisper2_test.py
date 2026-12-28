"""Experiment: does CrisperWhisper 2 transcribe the same recordings fully and consistently?

Runs in its own environment (.venv-cw2), so the app's packages aren't touched.
Run: .venv-cw2\\Scripts\\python.exe -m experiments.crisper2_test <recording name, or the start of one> ...
"""
import re
import sys
from pathlib import Path

from crisperwhisper import CrisperWhisperModel

RECORDINGS = Path("data/recordings")
RUNS = 3
FILLER = re.compile(r"\[(um|uh)\]", re.IGNORECASE)


def main() -> None:
    wavs = [next(iter(sorted(RECORDINGS.glob(f"{name}*"))), None) for name in sys.argv[1:]]
    if not wavs or None in wavs:
        raise SystemExit("Give the start of one or more recording names, e.g. 2026-12-16_1911")

    model = CrisperWhisperModel(backend="transformers", device="cuda")
    for wav in wavs:
        texts = [model.transcribe(wav, language="en").text for _ in range(RUNS)]
        fillers = [len(FILLER.findall(t)) for t in texts]
        words = [len(FILLER.sub(" ", t).split()) for t in texts]
        print(f"\n{wav.name}")
        print(f"  fillers {fillers}   words {words}   identical: {len(set(texts)) == 1}")
        out = Path("data") / f"cw2_{wav.stem}.txt"
        out.write_text("\n\n".join(texts), encoding="utf-8")
        print(f"  Full text: {out}")


if __name__ == "__main__":
    main()
