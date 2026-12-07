import math

from app.config import (
    CORRECT_BONUS, WRONG_PENALTY, REPEATED_WRONG_PENALTY,
    MASTERY_PASS_THRESHOLD, DIFFICULTY_LEVELS,
)


def normalized(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Score must be finite")
    return min(1.0, max(0.0, value))


def update_mastery(old: float, correct: bool, repeated_wrong: bool = False) -> float:
    delta = CORRECT_BONUS if correct else -WRONG_PENALTY - (REPEATED_WRONG_PENALTY if repeated_wrong else 0)
    return round(normalized(normalized(old) + delta), 4)


def difficulty_for(mastery: float, after_wrong: bool = False) -> str:
    mastery = normalized(mastery)
    index = 0 if mastery < .4 else 1 if mastery < .7 else 2
    return DIFFICULTY_LEVELS[max(0, index - int(after_wrong))]


def topic_outcome(mastery: float, attempts: int, max_attempts: int) -> str:
    if mastery >= MASTERY_PASS_THRESHOLD:
        return "passed"
    if attempts >= max_attempts:
        return "needs_manual_review"
    return "continue"
