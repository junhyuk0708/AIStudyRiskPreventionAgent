from app.services.evaluation import evaluate_trajectory


def test_missing_retrieval_and_invalid_order_fail():
    logs = [{"node": n, "status": "success", "topic": "rlhf", "source_grounded": True}
            for n in ["diagnose", "generate_quiz", "explain", "update_mastery"]]
    result = evaluate_trajectory(logs, {})
    assert not result["retrieval_grounding"]
    assert result["learning_flow_score"] < 1
    assert not result["task_completion"]


def test_duplicate_fingerprints_are_counted():
    result = evaluate_trajectory([
        {"node": "generate_quiz", "status": "success", "question_id": "q1", "fingerprint": "same"},
        {"node": "generate_quiz", "status": "success", "question_id": "q2", "fingerprint": "same"},
    ], {})
    assert result["duplicate_question_rate"] == .5
