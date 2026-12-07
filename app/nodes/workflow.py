from collections import Counter
import json

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import interrupt

from app.config import TOPICS, TOPIC_KEYWORDS
from app.prompts import load_skill
from app.repositories.student_repository import now
from app.services.content import public_question, QuestionExhaustedError, EvidenceError
from app.services.evaluation import evaluate_trajectory
from app.services.mastery_engine import difficulty_for, topic_outcome
from app.services.question_dedup import fingerprint
from app.services.risk_engine import diagnose
from app.services.api_connection import safe_error


def event(node: str, state: dict, tool: str | None = None, status: str = "success", **details) -> dict:
    # Log only explicit, non-secret fields. Never serialize configuration or raw exceptions.
    return {"timestamp": now(), "node": node, "tool": tool, "topic": state.get("current_topic"),
            "status": status, "input": {"student_id": state["student_id"]}, **details}


class WorkflowNodes:
    def __init__(self, settings, repository, content, tools):
        self.settings, self.repository, self.content, self.tools = settings, repository, content, tools

    def load_student(self, state):
        student = self.tools["get_student_history_tool"].invoke({"student_id": state["student_id"]})
        self.repository.start_session(state["student_id"], state["session_id"], student["mastery_score"])
        return {
            **{key: student[key] for key in ("mastery_score", "recent_accuracy", "wrong_history", "used_questions")},
            "initial_mastery": dict(student["mastery_score"]),
            "used_question_ids": [q["id"] for q in student["used_questions"]],
            "correct_count": 0, "wrong_count": 0, "attempt_count": 0, "topic_attempts": {},
            "topic_outcomes": {}, "current_question": None, "last_grade": None, "last_analysis": None,
            "last_answer": None, "session_completed": False, "stop_requested": False,
            "mastery_saved": True, "retrieved_docs": [], "report": {},
            "learning_log": [event("load_student", state, "get_student_history_tool")],
        }

    def diagnose(self, state):
        load_skill("exam-review")
        result = diagnose(state["mastery_score"], state["recent_accuracy"], state["wrong_history"])
        topics = [state["requested_topic"]] if state.get("requested_topic") else result["weak_topics"][:self.settings.max_session_topics]
        labels = " → ".join(TOPICS[t] for t in topics) or "복습이 필요한 주제가 없습니다."
        return {
            "risk_score": result["risk_score"], "initial_risk": result["risk_score"], "risk_details": result,
            "weak_topics": result["weak_topics"], "current_topic": topics[0] if topics else None,
            "topic_queue": topics[1:],
            "messages": [AIMessage(content=f"현재 위험도: {result['risk_score']:.2f} ({result['risk_level']}). 학습 순서: {labels}")],
            "learning_log": [event("diagnose", state, risk_score=result["risk_score"], selected_topics=topics)],
        }

    def retrieve_material(self, state):
        topic = state["current_topic"]
        query = " ".join([TOPICS[topic], *TOPIC_KEYWORDS[topic]])
        if state.get("requested_topic") == topic and state.get("user_request"):
            query = f"{state['user_request'][:500]} {TOPICS[topic]}"
        last_grade = state.get("last_grade")
        if last_grade and last_grade["topic"] == topic and not last_grade["correct"]:
            query = f"{last_grade['explanation'][:500]} {TOPICS[topic]}"
        try:
            docs = json.loads(self.tools["search_learning_material_tool"].invoke({"query": query, "topic": topic}))
            log = event("retrieve_material", state, "search_learning_material_tool", doc_count=len(docs))
        except Exception as exc:
            docs = []
            log = event("retrieve_material", state, "search_learning_material_tool", status="error", error_type=type(exc).__name__, doc_count=0)
        return {"retrieved_docs": docs, "source_grounded": False, "current_question": None, "learning_log": [log]}

    def explain(self, state):
        try:
            last_grade = state.get("last_grade")
            focus = last_grade["explanation"] if last_grade and not last_grade["correct"] and last_grade["topic"] == state["current_topic"] else ""
            result = self.content.explain(state["current_topic"], state["retrieved_docs"], state.get("last_analysis"), state.get("user_request", ""), focus)
            log = event("explain", state, source_grounded=result["source_grounded"])
        except Exception as exc:
            # Failed/unverifiable model output is never shown as grounded explanation.
            result = {"text": safe_error(exc)["message"], "source_grounded": False}
            log = event("explain", state, status="error", error_type=type(exc).__name__, source_grounded=False)
        return {"explanation": result["text"], "explanation_citations": result.get("citations", []), "source_grounded": result["source_grounded"],
                "messages": [AIMessage(content=result["text"])], "learning_log": [log]}

    def generate_quiz(self, state):
        topic = state["current_topic"]
        last_grade = state.get("last_grade")
        after_wrong = bool(last_grade and last_grade["topic"] == topic and not last_grade["correct"])
        difficulty = difficulty_for(state["mastery_score"][topic], after_wrong)
        learning_goal = last_grade["explanation"] if after_wrong else (state.get("user_request", "") if state.get("requested_topic") == topic else "")
        try:
            q = self.tools["generate_quiz_tool"].invoke({
                "topic": topic, "difficulty": difficulty,
                "retrieved_context": json.dumps(state["retrieved_docs"], ensure_ascii=False),
                "exclude_question_ids": state["used_question_ids"], "used_questions": state["used_questions"],
                "learning_goal": learning_goal,
            })
            # Last guard is independent of model/tool implementation.
            from app.services.question_dedup import ensure_unique
            ensure_unique(q, state["used_questions"], state["used_question_ids"])
            if q.get("source_grounded") and not state["retrieved_docs"]:
                raise EvidenceError("Cannot claim grounding with no retrieved documents")
            return {
                "current_question": q, "used_question_ids": [*state["used_question_ids"], q["id"]],
                "used_questions": [*state["used_questions"], q],
                "learning_log": [event("generate_quiz", state, "generate_quiz_tool", question_id=q["id"],
                                       fingerprint=fingerprint(q), difficulty=q["difficulty"], source_grounded=q.get("source_grounded", False))],
            }
        except Exception as exc:
            message = "아직 풀지 않은 문항이 부족합니다." if isinstance(exc, QuestionExhaustedError) else "근거가 부족하거나 문제 생성에 실패했습니다."
            return {"current_question": None,
                    "topic_outcomes": {**state["topic_outcomes"], topic: "needs_manual_review"},
                    "messages": [AIMessage(content=message + " 이 주제는 추가 복습으로 남깁니다.")],
                    "learning_log": [event("generate_quiz", state, "generate_quiz_tool", status="error", error_type=type(exc).__name__)]}

    def wait_for_answer(self, state):
        # No side effects before interrupt: the node restarts when Command(resume=...) arrives.
        response = interrupt({"question": public_question(state["current_question"]), "topic": state["current_topic"]})
        if isinstance(response, dict) and response.get("action") == "stop":
            return {"stop_requested": True, "learning_log": [event("wait_for_answer", state, action="stop")]}
        return {"last_answer": str(response), "messages": [HumanMessage(content=str(response))],
                "learning_log": [event("wait_for_answer", state, question_id=state["current_question"]["id"])]}

    def grade(self, state):
        q = state["current_question"]
        grade = self.tools["grade_answer_tool"].invoke({"question": q, "answer": state["last_answer"]})
        return {"last_grade": grade, "last_analysis": None,
                "correct_count": state["correct_count"] + int(grade["correct"]),
                "wrong_count": state["wrong_count"] + int(not grade["correct"]),
                "attempt_count": state["attempt_count"] + 1,
                "topic_attempts": {**state["topic_attempts"], q["topic"]: state["topic_attempts"].get(q["topic"], 0) + 1},
                "messages": [AIMessage(content=("정답입니다. " if grade["correct"] else "다시 확인해 볼까요? ") + grade["explanation"])],
                "learning_log": [event("grade", state, "grade_answer_tool", question_id=q["id"], correct=grade["correct"], fingerprint=fingerprint(q))]}

    def update_mastery(self, state):
        result = self.tools["update_mastery_tool"].invoke({"student_id": state["student_id"], "session_id": state["session_id"],
                                                         "question": state["current_question"], "grade": state["last_grade"]})
        history = self.repository.load(state["student_id"])
        risk = diagnose(history["mastery_score"], history["recent_accuracy"], history["wrong_history"])
        return {"mastery_score": history["mastery_score"], "wrong_history": history["wrong_history"],
                "recent_accuracy": history["recent_accuracy"], "risk_score": risk["risk_score"], "risk_details": risk,
                "mastery_saved": True,
                "learning_log": [event("update_mastery", state, "update_mastery_tool", mastery_after=result["mastery"], question_id=state["current_question"]["id"])]}

    def analyze_wrong(self, state):
        try:
            analysis = self.tools["analyze_wrong_answer_tool"].invoke({"question": state["current_question"], "grade": state["last_grade"], "retrieved_docs": state["retrieved_docs"]})
            status, detail = "success", {}
        except Exception as exc:
            analysis = {"error_type": "unknown", "reason": "오답 원인을 해석할 근거가 부족합니다.", "recommended_action": "자료의 정답 근거를 확인한 뒤 다른 문제를 풀어보세요."}
            status, detail = "error", {"error_type": type(exc).__name__}
        self.repository.save_analysis(state["session_id"], state["current_question"]["id"], analysis)
        return {"last_analysis": analysis, "wrong_history": self.repository.load(state["student_id"])["wrong_history"],
                "learning_log": [event("analyze_wrong", state, "analyze_wrong_answer_tool", status=status,
                                       question_id=state["current_question"]["id"], **detail)]}

    def mastery_router(self, state):
        topic = state["current_topic"]
        outcome = topic_outcome(state["mastery_score"][topic], state["topic_attempts"].get(topic, 0), self.settings.max_topic_attempts)
        return "retry" if outcome == "continue" else "advance"

    def advance_topic(self, state):
        topic, queue = state["current_topic"], state["topic_queue"]
        outcome = state["topic_outcomes"].get(topic) or topic_outcome(state["mastery_score"][topic], state["topic_attempts"].get(topic, 0), self.settings.max_topic_attempts)
        return {"topic_outcomes": {**state["topic_outcomes"], topic: outcome},
                "current_topic": queue[0] if queue else None, "topic_queue": queue[1:],
                "current_question": None, "last_analysis": None,
                "learning_log": [event("advance_topic", state, outcome=outcome)]}

    def generate_report(self, state):
        history = self.repository.load(state["student_id"])
        risk = diagnose(history["mastery_score"], history["recent_accuracy"], history["wrong_history"])
        counts = Counter(w["topic"] for w in history["wrong_history"])
        session_wrong = [w for w in history["wrong_history"] if w["session_id"] == state["session_id"]]
        report = {
            "student_id": state["student_id"], "session_id": state["session_id"], "session_completed": True,
            "completion_reason": "user_stopped" if state.get("stop_requested") else "study_plan_finished",
            "risk_before": state["initial_risk"], "risk_after": risk["risk_score"], "risk_level": risk["risk_level"],
            "risk_inputs": risk, "attempts": state["attempt_count"], "correct": state["correct_count"], "wrong": state["wrong_count"],
            "topics": [{"topic": topic, "label": TOPICS[topic], "before": state["initial_mastery"][topic],
                        "after": score, "change": round(score - state["initial_mastery"][topic], 4),
                        "attempts": state["topic_attempts"].get(topic, 0),
                        "outcome": state["topic_outcomes"].get(topic, "stopped" if state.get("stop_requested") and topic == state.get("current_topic") else "not_studied")}
                       for topic, score in history["mastery_score"].items()],
            "repeated_wrong_topics": [topic for topic, count in counts.items() if count >= 2],
            "error_type_distribution": dict(Counter(w["error_type"] for w in session_wrong)),
            "next_review_priorities": risk["weak_topics"],
            "needs_manual_review": [topic for topic, outcome in state["topic_outcomes"].items() if outcome == "needs_manual_review"],
            "mastery_saved": True,
        }
        log = event("generate_report", state)
        final_state = {**state, "session_completed": True, "mastery_saved": True, "report": report}
        report["evaluation"] = evaluate_trajectory([*state["learning_log"], log], final_state)
        report["execution_log"] = [*state["learning_log"], log]
        self.repository.finish_session(state["student_id"], state["session_id"], report)
        return {"report": report, "session_completed": True, "mastery_saved": True,
                "risk_score": risk["risk_score"], "risk_details": risk, "mastery_score": history["mastery_score"],
                "current_question": None, "learning_log": [log], "messages": [AIMessage(content="학습 리포트를 저장했습니다.")]}
