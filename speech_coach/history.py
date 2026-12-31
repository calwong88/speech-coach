"""Practice history: one JSON line per session, appended to data/history.jsonl."""
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from speech_coach.coach import PROMPT_VERSION, CoachFeedback, Problem
from speech_coach.metrics import SpeechMetrics
from speech_coach.pauses import LONG_PAUSE_S, Pause

HISTORY_FILE = Path("data/history.jsonl")
SCHEMA_VERSION = 4  # v4: speech_model. v3: question category. v2: duration from audio speech span; coach main_point/ending; prompt_version


def measurements(
        transcript: str, metrics: SpeechMetrics, pauses: list[Pause], speech_model: str
) -> dict:
    """The part of a record that comes from the audio, so it can be measured again later."""
    return {
        "schema_version": SCHEMA_VERSION,
        "speech_model": speech_model,
        "transcript": transcript,
        "metrics": asdict(metrics),
        "pauses": {
            "count": len(pauses),
            "long_count": sum(p.duration >= LONG_PAUSE_S for p in pauses),
            "total_s": round(sum(p.duration for p in pauses), 2),
        },
    }


def session_record(
        *,
        when: datetime,
        question: str,
        category: str,
        recording: Path,
        transcript: str,
        metrics: SpeechMetrics,
        pauses: list[Pause],
        feedback: CoachFeedback | None,
        problems: list[Problem],
        think: bool,
        model: str,
        speech_model: str,
) -> dict:
    """Everything worth keeping about one practice session, as plain JSON-ready data."""
    return {
        "timestamp": when.isoformat(timespec="seconds"),
        "question": question,
        "category": category,
        "recording": recording.name,
        **measurements(transcript, metrics, pauses, speech_model),
        "coach": None if feedback is None else {
            "model": model,
            "think": think,
            "prompt_version": PROMPT_VERSION,
            "feedback": feedback.model_dump(),
            "unverified_fields": sorted({p.field for p in problems}),
        },
    }


def remeasured(record: dict, new_measurements: dict) -> dict:
    """An old record with new measurements. The coach's feedback goes, because it judged the old transcript."""
    return {**record, **new_measurements, "coach": None}


def file_sha256(path: Path) -> str:
    """Fingerprint of a file's content: the same recording always gives the same value."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def append_session(record: dict, path: Path = HISTORY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_history(path: Path = HISTORY_FILE) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

