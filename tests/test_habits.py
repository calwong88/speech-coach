from datetime import date, datetime

import pytest

from speech_coach.habits import current_streak, practice_days, reminder, valid_topic, too_late, streak_summary

TODAY = date(2026, 12, 11)


def record(when: str, words: int = 60) -> dict:
    return {"timestamp": when, "metrics": {"word_count": words}}


def days(*day_numbers: int) -> set[date]:
    return {date(2026, 12, d) for d in day_numbers}


def test_practice_days_ignore_too_short_answers() -> None:
    records = [record("2026-12-10T20:00:00"), record("2026-12-11T09:00:00", words=3)]
    assert practice_days(records) == days(10)


def test_several_answers_on_one_day_count_once() -> None:
    records = [record("2026-12-10T08:00:00"), record("2026-12-10T21:00:00")]
    assert practice_days(records) == days(10)


def test_streak_includes_today_when_practised() -> None:
    assert current_streak(days(9, 10, 11), TODAY) == 3


def test_streak_survives_until_today_is_over() -> None:
    assert current_streak(days(9, 10), TODAY) == 2


def test_a_missed_day_breaks_the_streak() -> None:
    assert current_streak(days(7, 8, 10), TODAY) == 1


def test_no_practice_means_no_streak() -> None:
    assert current_streak(set(), TODAY) == 0


def test_no_reminder_once_you_have_practised_today() -> None:
    assert reminder(days(11), TODAY, "Why IAM?", "opener") is None


def test_reminder_mentions_the_streak_at_risk() -> None:
    note = reminder(days(9, 10), TODAY, "Why IAM?", "opener")
    assert "2-day streak" in note.message
    assert "Why IAM?" in note.message


def test_reminder_without_a_streak_invites_a_fresh_start() -> None:
    assert "new streak" in reminder(set(), TODAY, "Why IAM?", "opener").message


@pytest.mark.parametrize(
    ("topic", "ok"),
    [
        ("speech-coach", False),  # short and guessable
        ("x" * 19, False),  # one character too short
        ("has spaces in the topic name", False),
        ("x" * 65, False),  # over ntfy's 64-character limit
        ("speech-Zp3kQ_9vT2mWx8LrB4nYc7Hd", True),
    ],
)
def test_topic_must_be_long_and_url_safe(topic: str, ok: bool) -> None:
    assert valid_topic(topic) is ok


def test_reminders_stop_late_in_the_evening() -> None:
    assert too_late(datetime(2026, 12, 11, 22, 30))
    assert not too_late(datetime(2026, 12, 11, 19, 0))


def test_streak_summary_counts_today_once_practised() -> None:
    assert streak_summary(days(10, 11), TODAY) == "Practice streak: 2 days, including today."


def test_streak_summary_warns_when_today_is_still_open() -> None:
    assert "Practise today" in streak_summary(days(10), TODAY)


def test_streak_summary_with_no_streak() -> None:
    assert "none yet" in streak_summary(set(), TODAY)

