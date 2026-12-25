"""How would past sessions have scored? Checks the delivery-score thresholds against real practice."""
from statistics import median

from speech_coach.history import load_history
from speech_coach.progress import session_points
from speech_coach.questions import load_questions
from speech_coach.score import delivery_score

# History stores each session's category, not its target, so look the target up by category.
# Typed questions ("custom") and old sessions with no category get no target.
targets = {q.category: q.target_s for q in load_questions()}

points = session_points(load_history())  # real answers only, oldest first
scores = [
    delivery_score(
        duration_s=p.duration_s,
        fillers_per_minute=p.fillers_per_minute,
        long_pauses=p.long_pauses,
        pause_pct=p.pause_pct,
        target_s=targets.get(p.category),
    )
    for p in points
]

for p, s in zip(points, scores, strict=True):
    parts = ", ".join(f"{name} {points}" for name, points in s.parts.items())
    print(f"{p.when:%Y-%m-%d %H:%M}  {p.category:12} {s.total:>3}  ({parts})")

totals = [s.total for s in scores]
print(f"\n{len(scores)} sessions. Total: lowest {min(totals)}, median {median(totals)}, highest {max(totals)}")
for part in ["fillers", "long pauses", "pausing", "length"]:
    values = [s.parts[part] for s in scores if part in s.parts]
    print(f"{part:12} median {median(values):>5}   lowest {min(values):>3}   highest {max(values):>3}")
