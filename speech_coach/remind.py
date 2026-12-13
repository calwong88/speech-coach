"""Send today's practice reminder to your phone through ntfy, unless you've already practised.

    python -m speech_coach.remind            # send if you haven't practised today
    python -m speech_coach.remind --dry-run  # show the reminder without sending it
    python -m speech_coach.remind --force    # send even if you've practised (for testing)
"""
import argparse
import os
import urllib.request
from datetime import datetime

from dotenv import load_dotenv

from speech_coach.habits import Reminder, practice_days, reminder, too_late, valid_topic
from speech_coach.history import load_history
from speech_coach.questions import load_questions, resolve

NTFY_SERVER = "https://ntfy.sh"


def send(topic: str, note: Reminder) -> None:
    request = urllib.request.Request(
        f"{NTFY_SERVER}/{topic}",
        data=note.message.encode("utf-8"),
        headers={"Title": note.title, "Tags": "microphone", "Priority": "default"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Send today's practice reminder.")
    parser.add_argument("--dry-run", action="store_true", help="print the reminder instead of sending it")
    parser.add_argument("--force", action="store_true", help="send even if you've practised today")
    args = parser.parse_args()

    load_dotenv(override=True)  # .env is the single source of truth
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not valid_topic(topic):
        raise SystemExit("NTFY_TOPIC is missing or too short: set a random 20-64 character topic in .env")

    now = datetime.now()
    if too_late(now) and not args.force:
        print(f"{now:%y-%m-%d %H:%M}: too late in the day for a reminder, so skipped.")
        return
    today = now.date()
    days = practice_days(load_history())
    if args.force:
        days.discard(today)  # pretend you haven't practised yet; the streak stays accurate
    question = resolve("r", load_questions())
    note = reminder(days, today, question.text, question.category)

    if note is None:
        print(f"{today}: already practised today, so no reminder.")
        return
    if args.dry_run:
        print(f"{note.title}\n{note.message}")
        return
    try:
        send(topic, note)
    except OSError as error:
        raise SystemExit(f"Could not reach ntfy: {error}") from None
    print(f"{today}: reminder sent.")


if __name__ == "__main__":
    main()
