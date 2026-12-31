from datetime import datetime
from pathlib import Path

from speech_coach.coach import PROMPT_VERSION, CoachFeedback, Problem
from speech_coach.history import (
    append_session,
    file_sha256,
    load_history,
    measurements,
    remeasured,
    session_record,
)
from speech_coach.metrics import SpeechMetrics
from speech_coach.pauses import Pause

METRICS = SpeechMetrics(30.0, 60, 120.0, 2, 4.0, {"um": 2}, {}, [])
FEEDBACK = CoachFeedback(
    main_point="m",
    worked_quote="a",
    worked_why="b",
    fix_next="c",
    original_sentence="d",
    improved_sentence="e",
    ended_clearly=False,
    ending_note="g",
    next_attempt="f",
)


def make_record(**changes) -> dict:
    fields = {
        "when": datetime(2026, 10, 19, 21, 30),
        "question": "Why IAM?",
        "category": "opener",
        "recording": Path("data/recordings/x.wav"),
        "transcript": "hello",
        "metrics": METRICS,
        "pauses": [Pause(1.0, 3.5)],
        "feedback": FEEDBACK,
        "problems": [],
        "think": False,
        "model": "qwen3:14b",
        "speech_model": "speech-model-1",
    }
    return session_record(**(fields | changes))


def test_record_summarises_pauses_and_keeps_metrics() -> None:
    record = make_record()
    assert record["pauses"] == {"count": 1, "long_count": 1, "total_s": 2.5}
    assert record["metrics"]["filler_count"] == 2
    assert record["recording"] == "x.wav"


def test_unverified_fields_are_recorded() -> None:
    record = make_record(problems=[Problem("worked_quote", "not in the transcript")])
    assert record["coach"]["unverified_fields"] == ["worked_quote"]


def test_session_without_coaching_has_no_coach_section() -> None:
    assert make_record(feedback=None)["coach"] is None


def test_sessions_round_trip_through_the_files(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    append_session(make_record(question="Q1"), path)
    append_session(make_record(question="Q2"), path)
    assert [r["question"] for r in load_history(path)] == ["Q1", "Q2"]


def test_missing_history_file_is_empty(tmp_path: Path) -> None:
    assert load_history(tmp_path / "missing.jsonl") == []


def test_record_carries_both_version() -> None:
    record = make_record()
    assert record["schema_version"] == 4
    assert record["coach"]["prompt_version"] == PROMPT_VERSION
    assert record["speech_model"] == "speech-model-1"


def test_same_recording_gives_the_same_fingerprint(tmp_path: Path) -> None:
    first, copy, other = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav"
    first.write_bytes(b"RIFF one answer")
    copy.write_bytes(b"RIFF one answer")  # same contents, different name
    other.write_bytes(b"RIFF another answer")
    assert file_sha256(first) == file_sha256(copy)
    assert file_sha256(first) != file_sha256(other)


def test_remeasuring_replaces_measurements_and_keeps_the_session() -> None:
    old = make_record()
    better = SpeechMetrics(30.0, 55, 110.0, 7, 14.0, {"um": 7}, {}, [])
    new = remeasured(old, measurements("hello again", better, [], "speech-model-2"))
    assert new["metrics"]["filler_count"] == 7
    assert new["transcript"] == "hello again"
    assert new["speech_model"] == "speech-model-2"
    for unchanged in ("timestamp", "question", "category", "recording"):
        assert new[unchanged] == old[unchanged]


def test_remeasuring_removes_feedback_on_the_old_transcript() -> None:
    old = make_record()
    assert old["coach"] is not None
    assert remeasured(old, measurements("hello", METRICS, [], "speech-model-2"))["coach"] is None
