"""Transcribe and measure every saved recording again with the current speech model.

Run: python -m speech_coach.remeasure
The original history file is only read, never changed.
"""
import json

from speech_coach.history import HISTORY_FILE, load_history, measurements, remeasured
from speech_coach.pipeline import analyze_recording
from speech_coach.practice import RECORDINGS
from speech_coach.transcriber import MODEL_NAME, Transcriber

REMEASURED_FILE = HISTORY_FILE.with_name("history.remeasured.jsonl")


def main() -> None:
    records = load_history()
    transcriber = Transcriber()
    results = []
    changed = missing = 0
    for i, record in enumerate(records, start=1):
        label = f"{i:>3}/{len(records)}  {record['recording']}"
        wav = RECORDINGS / record["recording"]
        if record.get("speech_model") == MODEL_NAME:
            results.append(record)  # already measured with this model
            print(f"{label}  already up to date")
        elif not wav.exists():
            results.append(record)
            missing += 1
            print(f"{label}  recording missing, kept as it was")
        else:
            a = analyze_recording(wav, transcriber)
            new = remeasured(record, measurements(a.transcript, a.metrics, a.pauses, MODEL_NAME))
            results.append(new)
            changed += 1
            before, after = record["metrics"], new["metrics"]
            print(
                f"{label}  fillers {before['filler_count']:>2} -> {after['filler_count']:>2}"
                f"   words {before['word_count']:>3} -> {after['word_count']:>3}"
            )

    text = "".join(json.dumps(r) + "\n" for r in results)
    REMEASURED_FILE.write_text(text, encoding="utf-8")
    print(f"\n{len(records)} sessions: {changed} measured again, {missing} missing a recording.")
    print(f"Wrote {REMEASURED_FILE}. {HISTORY_FILE} was not changed.")


if __name__ == "__main__":
    main()
