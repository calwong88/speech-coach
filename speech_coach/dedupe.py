"""Find history entries that came from the same recording, and write a cleaned copy.

Run: python -m speech_coach.dedupe
The original history file is only read, never changed.
"""
import json

from speech_coach.history import HISTORY_FILE, file_sha256

RECORDINGS = HISTORY_FILE.parent / "recordings"
CLEANED_FILE = HISTORY_FILE.with_name("history.cleaned.jsonl")


def find_repeats(fingerprints: list[str | None]) -> dict[int, int]:
    """Map each repeat's position to the position of the first entry with the same recording.

    None means the recording is missing, so nothing can be proved and the entry is kept.
    """
    first_seen: dict[str, int] = {}
    repeats: dict[int, int] = {}
    for i, fingerprint in enumerate(fingerprints):
        if fingerprint is None:
            continue
        if fingerprint in first_seen:
            repeats[i] = first_seen[fingerprint]
        else:
            first_seen[fingerprint] = i
    return repeats


def fingerprint_of(record: dict) -> str | None:
    wav = RECORDINGS / record["recording"]
    return file_sha256(wav) if wav.exists() else None


def describe(record: dict) -> str:
    fillers = record["metrics"]["filler_count"]
    return f"{record['recording']}  fillers {fillers:>2}  {record['question'][:50]}"


def main() -> None:
    lines = [x for x in HISTORY_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    records = [json.loads(line) for line in lines]
    fingerprints = [fingerprint_of(r) for r in records]
    repeats = find_repeats(fingerprints)

    for i, first in repeats.items():
        print(f"repeat: {describe(records[i])}")
        print(f"    of: {describe(records[first])}\n")

    # Keep the original lines exactly as they are, rather than rewriting the JSON.
    kept = [line for i, line in enumerate(lines) if i not in repeats]
    CLEANED_FILE.write_text("\n".join(kept) + "\n", encoding="utf-8")

    print(f"{len(lines)} entries: {len(kept)} kept, {len(repeats)} repeats removed.")
    print(f"{fingerprints.count(None)} kept without checking, because the recording is missing.")
    print(f"Wrote {CLEANED_FILE}. {HISTORY_FILE} was not changed.")


if __name__ == "__main__":
    main()
