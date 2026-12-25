"""Delivery score: one number from 0 to 100 for how an answer was delivered.

Pure arithmetic on numbers the app already measures. No AI, no audio: the same
measurements always give the same score, so scores can be tracked, tested and
recomputed for every past session in the history.
"""
from dataclasses import dataclass

# Each part scores 100 at "best" or better, 0 at "worst" or beyond, and falls in a
# straight line between. These are starting points, to be checked agains real sessions.
FILLERS_PER_MIN = (0.0, 6.0)      # (best, worst)
LONG_PAUSES_PER_MIN = (0.0, 4.0)  # per minute, so long and short answers are judged fairly
PAUSE_PCT = (30.0, 60.0)          # share of the answer spent silent
LENGTH_SLACK = 0.5                # length scores 0 at 50% under the target's minimum or over its maximum


@dataclass(frozen=True)
class DeliveryScore:
    total: int             # 0-100: the average of the parts
    parts: dict[str, int]  # each part 0-100, e.g. {"fillers": 70, "long pauses": 100}


def delivery_score(
    *,
    duration_s: float,
    fillers_per_minute: float,
    long_pauses: int,
    pause_pct: float,
    target_s: tuple[int, int] | None,
) -> DeliveryScore:
    """Score one answer. Questions with no target length are scored without a length part."""
    if duration_s <= 0:
        return DeliveryScore(0, {})
    minutes = duration_s / 60
    parts = {
        "fillers": _linear(fillers_per_minute, *FILLERS_PER_MIN),
        "long pauses": _linear(long_pauses / minutes, *LONG_PAUSES_PER_MIN),
        "pausing": _linear(pause_pct, *PAUSE_PCT),
    }
    if target_s is not None:
        parts["length"] = _length(duration_s, target_s)
    total = round(sum(parts.values()) / len(parts))
    return DeliveryScore(total, parts)


def _linear(value: float, best: float, worst: float) -> int:
    """100 at best or better, 0 at worst or beyond, in a straight line between."""
    fraction = (worst - value) / (worst - best)
    return round(100 * min(1.0, max(0.0, fraction)))


def _length(duration_s: float, target_s: tuple[int, int]) -> int:
    low, high = target_s
    if duration_s < low:
        return _linear(duration_s, low, low * (1 - LENGTH_SLACK))
    if duration_s > high:
        return _linear(duration_s, high, high * (1 + LENGTH_SLACK))
    return 100


def format_score(score: DeliveryScore) -> str:
    """e.g. 'Delivery score:  78/100 (fillers 70, long pauses 100, pausing 80, length 60)'"""
    details = ", ".join(f"{name} {points}" for name, points in score.parts.items())
    return f"Delivery score:   {score.total}/100 ({details})"

