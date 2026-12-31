"""Experiment: are CrisperWhisper 2's word times good enough for the app, and does it fit on the GPU?

Uses the app's own cleanup, pause detection and annotation code.
Run: .venv-cw2\\Scripts\\python.exe -m experiments.crisper2_timing <recording name, or the start of one> ...
"""
import re
import sys
from pathlib import Path

import torch
from crisperwhisper import CrisperWhisperModel
from transformers.utils import logging

from speech_coach.annotate import annotate
from speech_coach.pauses import find_pauses, load_audio, speech_span
from speech_coach.words import Word, drop_words_after, split_token

RECORDINGS = Path("data/recordings")
EDGE_S = 0.3  # aword this close to the edge of a pause isn't counted as inside it


def main() -> None:
    wavs = [next(iter(sorted(RECORDINGS.glob(f"{name}*"))), None) for name in sys.argv[1:]]
    if not wavs or None in wavs:
        raise SystemExit("Give the start of one or more recording names, e.g. 2026-12-16_1911")

    logging.set_verbosity_error()  # hide the library's developer messages
    model = CrisperWhisperModel(backend="transformers", device="cuda")
    for wav in wavs:
        result = model.transcribe(wav, language="en", word_timestamps=True)
        words = [
            Word(text, w.start, w.end)
            for w in result.words
            for text in split_token(w.word.strip())
        ]
        samples, rate = load_audio(wav)
        pauses = find_pauses(samples, rate)
        _, speech_end = speech_span(samples, rate)

        inside = [
            w for w in words
            if any(p.start + EDGE_S < w.start < p.end - EDGE_S for p in pauses)
        ]
        dropped = words[len(drop_words_after(words, speech_end)):]
        fillers = sum(w.text in {"um", "uh"} for w in words)
        tags = sorted(set(re.findall(r"\[[^\]]+\]", result.text)))

        print(f"\n{wav.name}")
        print(f"  transcribed in {result.processing_time:.1f} s (recording: {result.duration:.0f} s)")
        print(f"  words {len(words) - fillers}   fillers {fillers}   tags {tags}")
        print(f"  words placed inside a pause: {len(inside)}")
        print(f"  last word starts at {words[-1].start:.1f} s, speech ends at {speech_end:.1f} s")
        print(f"  words the end filter would drop: {[w.text for w in dropped]}")
        out = Path("data") / f"cw2_timing_{wav.stem}.txt"
        out.write_text(annotate(words, pauses), encoding="utf-8")
        print(f"  Annotated transcript: {out}")

    print(f"\nMost GPU memory used: {torch.cuda.max_memory_reserved() / 1024**3:.1f} GB")


if __name__ == "__main__":
    main()
