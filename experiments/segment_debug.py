"""Experiment: which parts of a recording does the speech model struggle with?

Run: python -m experiments.segment_debug <recording name, or the start of one> ...
Prints numbers only. The full text goes to data/segments_<recording>.txt, to check by listening.
"""
import sys
from pathlib import Path

from experiments.transcriber_v1 import Transcriber

RECORDINGS = Path("data/recordings")
RUNS = [
    ("Default, run 1", {}),
    ("Default, run 2", {}),
    ("Temperature 0", {"temperature": 0.0}),
]


def main() -> None:
    wavs = [next(iter(sorted(RECORDINGS.glob(f"{name}*"))), None) for name in sys.argv[1:]]
    if not wavs or None in wavs:
        raise SystemExit("Give the start of one or more recording names, e.g. 2026-12-16_1911")

    model = Transcriber()._model  # the raw model, because Transcriber only returns words
    for wav in wavs:
        report = []
        print(f"\n{wav.name}")
        for label, overrides in RUNS:
            segments, _info = model.transcribe(
                str(wav),
                language="en",
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                condition_on_previous_text=False,
                **overrides,
            )
            print(f"  {label}")
            report.append(f"=== {label} ===")
            for s in segments:
                numbers = (
                    f"{s.start:6.1f}-{s.end:5.1f} s  temp {s.temperature:.1f}  "
                    f"confidence {s.avg_logprob:5.2f}  repetition {s.compression_ratio:4.1f}  "
                    f"words {len(s.words):>3}"
                )
                print(f"    {numbers}")
                report.append(f"{numbers}\n    {s.text.strip()}")
            report.append("")
        out = Path("data") / f"segments_{wav.stem}.txt"
        out.write_text("\n".join(report), encoding="utf-8")
        print(f"  Full text: {out}")


if __name__ == "__main__":
    main()
