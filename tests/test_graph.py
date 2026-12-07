import pytest

from app.services.content import public_question


def solve(agent, thread, state, wrong=False):
    q = state["current_question"]
    index = (q["answer_index"] + 1) % 4 if wrong else q["answer_index"]
    return agent.answer(thread, q["id"], str(index + 1))


def test_full_adaptive_learning_loop(agent):
    thread, state = agent.start()
    assert state["current_topic"] == "llm_evaluation"
    first_id = state["current_question"]["id"]
    assert "answer_index" not in public_question(state["current_question"])
    state = solve(agent, thread, state, wrong=True)
    assert state["mastery_score"]["llm_evaluation"] == .23
    assert state["last_analysis"]["error_type"] == "concept_confusion"
    assert state["current_question"]["id"] != first_id
    while not state["session_completed"]:
        state = solve(agent, thread, state)
    report = state["report"]
    assert report["attempts"] == 12
    assert all(row["attempts"] <= 4 for row in report["topics"])
    assert report["evaluation"]["retrieval_grounding"]
    assert report["evaluation"]["learning_flow_score"] == 1
    assert report["evaluation"]["adaptive_behavior"]
    assert report["evaluation"]["task_completion"]
    assert report["evaluation"]["duplicate_question_rate"] == 0
    assert agent.repository.get_report(state["session_id"])["evaluation"] == report["evaluation"]


def test_max_attempts_and_last_wrong_still_analyzed(agent):
    thread, state = agent.start(topic="rlhf")
    while not state["session_completed"]:
        state = solve(agent, thread, state, wrong=True)
    assert state["attempt_count"] == 4
    assert state["topic_outcomes"]["rlhf"] == "needs_manual_review"
    assert len([e for e in state["learning_log"] if e["node"] == "analyze_wrong"]) == 4
    assert state["report"]["evaluation"]["adaptive_behavior"]


def test_pass_moves_to_next_topic(agent):
    thread, state = agent.start(topic="transformer")
    state = solve(agent, thread, state)
    assert state["session_completed"]
    assert state["topic_outcomes"]["transformer"] == "passed"
    assert state["mastery_score"]["transformer"] == .78


def test_invalid_and_stale_submissions_do_not_mutate_mastery(agent):
    thread, state = agent.start(topic="top_k_top_p")
    qid = state["current_question"]["id"]
    with pytest.raises(ValueError):
        agent.answer(thread, qid, "5")
    assert agent.state(thread)["attempt_count"] == 0
    solve(agent, thread, state)
    with pytest.raises(ValueError):
        agent.answer(thread, qid, "1")
    assert agent.state(thread)["attempt_count"] == 1


def test_report_generation_without_llm(agent):
    thread, state = agent.start()
    state = agent.finish(thread)
    assert state["report"]["attempts"] == 0
    assert state["report"]["completion_reason"] == "user_stopped"
    assert state["report"]["evaluation"]["task_completion"]


def test_students_and_sessions_are_isolated(agent):
    alice, a = agent.start("alice", topic="rlhf")
    bob, b = agent.start("bob", topic="top_k_top_p")
    solve(agent, alice, a, wrong=True)
    assert agent.state(bob)["mastery_score"]["rlhf"] == .5
    assert agent.state(bob)["current_topic"] == "top_k_top_p"
    assert alice != bob


def test_no_weak_topics_generates_report_immediately(agent):
    agent.repository.load("ready")
    with agent.repository.connection() as db:
        db.execute("UPDATE topic_mastery SET mastery=.9 WHERE student_id='ready'")
    _, state = agent.start("ready")
    assert state["session_completed"] and state["attempt_count"] == 0


def test_question_exhaustion_does_not_repeat(agent):
    thread, state = agent.start(topic="rlhf")
    while not state["session_completed"]:
        state = solve(agent, thread, state, wrong=True)
    _, next_state = agent.start(topic="rlhf")
    assert next_state["session_completed"]
    assert next_state["attempt_count"] == 0
    assert next_state["topic_outcomes"]["rlhf"] == "needs_manual_review"


def test_missing_materials_end_in_manual_review(agent, monkeypatch):
    monkeypatch.setattr(agent.index, "search", lambda *args, **kwargs: [])
    _, state = agent.start(topic="rlhf")
    assert state["session_completed"] and state["attempt_count"] == 0
    assert not state["source_grounded"]
    assert not state["report"]["evaluation"]["retrieval_grounding"]
    assert state["topic_outcomes"]["rlhf"] == "needs_manual_review"


def test_previous_topic_wrong_does_not_lower_new_topic_difficulty(agent):
    thread, state = agent.start()
    while state["current_topic"] != "top_k_top_p":
        state = solve(agent, thread, state, wrong=True)
    assert state["current_question"]["requested_difficulty"] == "intermediate"


def test_specific_question_and_wrong_answer_guide_retrieval(agent, monkeypatch):
    queries = []
    original_search = agent.index.search
    def search(query, topic):
        queries.append(query)
        return original_search(query, topic)
    monkeypatch.setattr(agent.index, "search", search)
    request = "BLEU의 길이 패널티와 정밀도를 설명해줘"
    thread, state = agent.start(topic="llm_evaluation", request=request)
    assert request in queries[0]
    assert "BLEU" in state["current_question"]["explanation"]
    explanation = state["current_question"]["explanation"]
    solve(agent, thread, state, wrong=True)
    assert explanation in queries[-1]
