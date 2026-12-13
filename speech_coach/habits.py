"""Practice habits from the history file: which days you practised, your streak, and
today's reminder. Pure functions: no network and no clock of their own (today is passed in),
so everything here is testable."""
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from speech_coach.metrics import MIN_WORDS_FOR_COACHING

# ntfy topics are effectively passwords: long, and only URL-safe characters.
TOPIC_PATTERN = re.compile(r"[A-Za-z0-9_-]{20,64}")
LATEST_REMINDER_HOUR = 22  # a reminder caught up after a missed run is pointless late at night


@dataclass(frozen=True)
class Reminder:
    title: str
    message: str


def practice_days(records: Iterable[dict]) -> set[date]:
    """Days with at least one real practice answer (microphone tests don't count)."""
    return {
        datetime.fromisoformat(r["timestamp"]).date()
        for r in records
        if r["metrics"]["word_count"] >= MIN_WORDS_FOR_COACHING
    }


def current_streak(days: set[date], today: date) -> int:
    """Consecutive practice dasys up to today. If you haven't practised yet today,
    the streak still counts up to yesterday: it only breaks once today is over."""
    day = today if today in days else today - timedelta(days=1)
    streak = 0
    while day in days:
        streak += 1
        day -= timedelta(days=1)
    return streak


def reminder(days: set[date], today: date, question: str, category: str) -> Reminder | None:
    """Today's reminder, or None if you've already practised today."""
    if today in days:
        return None
    streak = current_streak(days, today)
    if streak:
        nudge = f"You're on a {streak}-day streak. Practise today to keep it going."
    else:
        nudge = "Start a new streak today: one question, two attempts."
    return Reminder(
        title="Time for your speaking practice",
        message=f"Today's question ({category}): {question}\n{nudge}",
    )


def valid_topic(topic: str) -> bool:
    """A long, URL-safe topic name. The code can't judge randomness, but it can refuse short ones."""
    return TOPIC_PATTERN.fullmatch(topic) is not None


def too_late(now: datetime) -> bool:
    """Don't send reminders late at night, for example when a missed 7 pm run catches up at 1 a.m."""
    return now.hour >= LATEST_REMINDER_HOUR


def streak_summary(days: set[date], today: date) -> str:
    """One line for the Progress tab."""
    streak = current_streak(days, today)
    if streak == 0:
        return "Practice streak: none yet. One answer today starts it."
    unit = "day" if streak == 1 else "days"
    if today in days:
        return f"Practice streak: {streak} {unit}, including today."
    return f"Practice streak: {streak} {unit}. Practise today to keep it going."

