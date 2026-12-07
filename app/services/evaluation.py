"""Evaluate observed node/tool trajectories, not model self-reported compliance."""
from collections import Counter


def evaluate_trajectory(logs: list[dict], state: dict) -> dict:
    successful = [event for event in logs if event.get("status") == "success"]
    grounded, flow_checks, adaptive = [], [], []
    retrieved_topic, stage = None, None
    diagnosed = False
    active_question = None
    cycle_topic = None
    quizzes = []
    for event in successful:
        node, topic = event["node"], event.get("topic")
        if node == "diagnose":
            diagnosed = True
        elif node == "retrieve_material":
            retrieved_topic = topic if event.get("doc_count", 0) > 0 else None
            cycle_topic = topic
            stage = "retrieve"
        elif node == "explain":
            grounded.append(retrieved_topic == topic and event.get("source_grounded", False))
            flow_checks.append(diagnosed and stage == "retrieve" and cycle_topic == topic)
            stage = "explain"
        elif node == "generate_quiz":
            grounded.append(retrieved_topic == topic and event.get("source_grounded", False))
            flow_checks.append(stage == "explain" and cycle_topic == topic)
            stage = "quiz"
            active_question = event.get("question_id")
            quizzes.append(event)
        elif node == "grade":
            flow_checks.append(stage == "quiz" and cycle_topic == topic and active_question == event.get("question_id"))
            stage = "grade"
        elif node == "update_mastery":
            flow_checks.append(stage == "grade" and cycle_topic == topic and active_question == event.get("question_id"))
            stage = "update"
    for index, event in enumerate(successful):
        if event["node"] != "grade" or event.get("correct", True):
            continue
        following = successful[index + 1:]
        next_grade = next((i for i, e in enumerate(following) if e["node"] == "grade"), len(following))
        section = following[:next_grade]
        analysis_index = next((i for i, e in enumerate(section) if e["node"] == "analyze_wrong" and e.get("question_id") == event.get("question_id")), None)
        next_quiz = next((e for e in section if e["node"] == "generate_quiz"), None)
        if analysis_index is None:
            adaptive.append(False)
        elif next_quiz and next_quiz.get("topic") == event.get("topic"):
            after_analysis = section[analysis_index + 1:section.index(next_quiz)]
            adaptive.append(any(e["node"] == "retrieve_material" and e.get("doc_count", 0) > 0 for e in after_analysis)
                            and next_quiz.get("question_id") != event.get("question_id")
                            and next_quiz.get("fingerprint") != event.get("fingerprint"))
        else:
            adaptive.append(state.get("topic_outcomes", {}).get(event.get("topic")) in {"passed", "needs_manual_review"} or state.get("stop_requested", False))
    counts = Counter(q.get("fingerprint", q.get("question_id")) for q in quizzes)
    duplicates = sum(count - 1 for count in counts.values())
    return {
        "retrieval_grounding": all(grounded) and not any(e.get("status") == "error" and e["node"] in {"retrieve_material", "explain", "generate_quiz"} for e in logs),
        "grounding_checks": len(grounded),
        "learning_flow_score": round(sum(flow_checks) / len(flow_checks), 4) if flow_checks else float(diagnosed),
        "adaptive_behavior": all(adaptive),
        "adaptive_checks": len(adaptive),
        "duplicate_question_rate": round(duplicates / len(quizzes), 4) if quizzes else 0.0,
        "task_completion": bool(state.get("session_completed") and state.get("mastery_saved") and state.get("report")
                                and any(e["node"] == "generate_report" for e in successful)),
        "failed_events": sum(e.get("status") == "error" for e in logs),
    }
