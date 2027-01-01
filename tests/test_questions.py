import random

import pytest

from speech_coach.questions import (
    DEFAULT_QUESTION,
    Question,
    coaching_context,
    find,
    length_verdict,
    load_questions,
    resolve,
    targets_by_category,
)

BANK = load_questions()


def test_bank_file_is_valid() -> None:
    # Guards the TOML file itself: a typo there fails here, not mid-practice.
    assert len(BANK) >= 20
    for q in BANK:
        assert q.text.strip()
        if q.target_s is not None:
            low, high = q.target_s
            assert 0 < low < high


def test_enter_gives_the_default_question() -> None:
    q = resolve("", BANK)
    assert q.text == DEFAULT_QUESTION
    assert q.category == "opener"


def test_r_picks_from_the_bank() -> None:
    assert resolve("r", BANK, random.Random(0)) in BANK


def test_r_with_a_category_stays_in_it() -> None:
    assert resolve("r explain", BANK, random.Random(0)).category == "explain"


def test_unknown_category_falls_bank_to_any_question() -> None:
    assert resolve("r nonsense", BANK, random.Random(0)) in BANK


def test_typed_bank_question_keeps_its_target() -> None:
    q = resolve("what is mfa, and why is it important?", BANK)
    assert q.category == "explain"
    assert q.target_s == (45, 60)


def test_your_own_question_is_custom_with_no_target() -> None:
    assert resolve("What's your favorite colour?", BANK) == Question(
        "What's your favorite colour?", "custom", None
    )


def test_find_returns_none_when_missing() -> None:
    assert find(BANK, "not a real question") is None


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (50.0, "shorter than the 60-90 s target"),
        (75.0, "within the 60-90 s target"),
        (102.0, "longer than the 60-90 s target"),
    ],
)
def test_length_verdict(duration: float, expected: str) -> None:
    assert length_verdict(duration, (60, 90)) == expected


def test_no_target_means_no_verdict() -> None:
    assert length_verdict(102.0, None) == ""


def test_conversation_questions_get_no_career_context() -> None:
    q = Question("What did you do last weekend?", "conversation", None)
    assert coaching_context(q, "targeting IAM roles") == ""


def test_interview_questions_keep_career_context() -> None:
    q = Question("Why IAM?", "custom", None)
    assert coaching_context(q, "targeting IAM roles") == "targeting IAM roles"


def test_no_duplicate_questions() -> None:
    # Two copies of one question would make it come up twice as oten in random practice.
    texts = [q.text.lower() for q in BANK]
    duplicates = {t for t in texts if texts.count(t) > 1}
    assert not duplicates, f"Duplicate questions: {duplicates}"


def test_targets_by_category() -> None:
    targets = targets_by_category(BANK)
    assert targets["explain"] == (45, 60)
    assert targets["conversation"] is None
