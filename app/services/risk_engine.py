from collections import Counter

from app.config import MASTERY_PASS_THRESHOLD, RISK_WEIGHTS, RISK_STABLE_THRESHOLD, RISK_HIGH_THRESHOLD
from app.services.mastery_engine import normalized


def calculate_risk(recent_accuracy: float, weak_topic_ratio: float, repeated_error_ratio: float) -> float:
    values = (1 - normalized(recent_accuracy), normalized(weak_topic_ratio), normalized(repeated_error_ratio))
    return round(sum(w * v for w, v in zip(RISK_WEIGHTS, values)), 4)


def risk_label(score: float) -> str:
    return "stable" if score < RISK_STABLE_THRESHOLD else "review" if score < RISK_HIGH_THRESHOLD else "high_risk"


def diagnose(mastery: dict[str, float], recent_accuracy: float, wrong_history: list[dict]) -> dict:
    weak = sorted((t for t, m in mastery.items() if m < MASTERY_PASS_THRESHOLD), key=lambda t: (mastery[t], t))
    counts = Counter(item["topic"] for item in wrong_history)
    repeats = sum(max(0, count - 1) for count in counts.values())
    ratio = repeats / len(wrong_history) if wrong_history else 0.0
    weak_ratio = len(weak) / len(mastery) if mastery else 0.0
    score = calculate_risk(recent_accuracy, weak_ratio, ratio)
    return {
        "risk_score": score, "risk_level": risk_label(score), "weak_topics": weak,
        "recent_accuracy": normalized(recent_accuracy), "weak_topic_ratio": weak_ratio,
        "repeated_error_ratio": ratio,
    }
