import pytest

from speech_coach.score import DeliveryScore, delivery_score, format_score

PERFECT = {
    "duration_s": 60.0,
    "fillers_per_minute": 0.0,
    "long_pauses": 0,
    "pause_pct": 20.0,
    "target_s": (45, 60),
}


def score(**changes) -> DeliveryScore:
    return delivery_score(**(PERFECT | changes))


def test_a_clean_answer_on_target_scores_100() -> None:
    assert score() == DeliveryScore(100, {"fillers": 100, "long pauses": 100, "pausing": 100, "length": 100})


@pytest.mark.parametrize(
    ("changes", "part", "expected"),
    [
        ({"fillers_per_minute": 3.0}, "fillers", 70),        # 30% of the way from 0 to 10 per minute
        ({"fillers_per_minute": 12.0}, "fillers", 0),        # beyond the worst never goes negative
        ({"long_pauses": 2}, "long pauses", 50),             # 2 in one minute: halfway to 4
        ({"pause_pct": 45.0}, "pausing", 50),                # halfway from 30% to 60%
        ({"pause_pct": 10.0}, "pausing", 100),               # better than best is still 100
        ({"duration_s": 33.75}, "length", 50),               # halfway between 45 s and 22.5 s
        ({"duration_s": 75.0}, "length", 50),                # halfway between 60 s and 90 s
        ({"duration_s": 20.0}, "length", 0),
    ],
)
def test_each_part(changes: dict, part: str, expected: int) -> None:
    assert score(**changes).parts[part] == expected


def test_long_pauses_are_judged_per_minute() -> None:
    # Two long pauses in a two-minute answer is half as many per minute as in a one-minute one.
    short = score(long_pauses=2, duration_s=60.0, target_s=None)
    long = score(long_pauses=2, duration_s=120.0, target_s=None)
    assert short.parts["long pauses"] == 50
    assert long.parts["long pauses"] == 75


def test_the_total_is_the_average_of_the_parts() -> None:
    s = score(fillers_per_minute=3.0, pause_pct=45.0)  # parts: 70, 100, 50, 100
    assert s.total == 80


def test_no_target_means_no_length_part() -> None:
    s = score(target_s=None, duration_s=300.0)
    assert "length" not in s.parts
    assert s.total == 100


def test_same_measurements_always_give_the_same_score() -> None:
    assert score(fillers_per_minute=4.5) == score(fillers_per_minute=4.5)


def test_empty_answer_scores_zero() -> None:
    assert score(duration_s=0.0) == DeliveryScore(0, {})


def test_format_shows_total_and_every_part() -> None:
    text = format_score(score(fillers_per_minute=3.0))
    assert text == "Delivery score:   92/100 (fillers 70, long pauses 100, pausing 100, length 100)"
