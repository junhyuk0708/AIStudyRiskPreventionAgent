"""Fast deterministic CBT path; AI imports and API calls occur only on explicit feedback."""
import time

from app.config import PROJECT_ROOT, Settings
from app.repositories.cbt_repository import CBTRepository
from app.services.api_connection import safe_error
from app.services.cbt_materials import (PilotBank, available_questions, check_prompt, load_catalog, materials_for,
                                       repeated_errors, supports_understanding, understanding_topics, with_evidence_options)
from app.services.cbt_grading import grade_answer


class CBTService:
    def __init__(self, repository, bank, root=PROJECT_ROOT):
        self.repository, self.bank, self.root = repository, bank, root

    def bank_for(self, session_id):
        return PilotBank(**self.repository.session(session_id)["bank"])

    def current(self, session_id):
        session = self.repository.session(session_id)
        return PilotBank(**session["bank"]).question(session["current_question"])

    def answer(self, session_id, question_id, selected, previously_seen=False):
        started = time.perf_counter()
        session = self.repository.session(session_id)
        if session["finished_at"] or session["current_question"] != question_id:
            raise ValueError("현재 풀이 중인 문항이 아닙니다.")
        question = self.current(session_id)
        grade = grade_answer(question, selected)
        old = next((a for a in self.repository.attempts(session_id) if a["question_id"] == question_id), None)
        if old:
            return old
        shown = next((e for e in self.repository.events(session_id, "question_shown") if e["payload"]["question_id"] == question_id), None)
        result = {"question_id": question_id, "group": question["group"], "topic": question["topic"],
                  "understanding_topics": understanding_topics(question),
                  "kind": question["kind"], **grade,
                  "previously_seen": bool(previously_seen or self.repository.seen_before(session_id, question["group"])),
                  "shown_at": shown["created_at"] if shown else None, "api_calls": 0}
        return self.repository.save_attempt(session_id, result, round(time.perf_counter() - started, 4))

    def history(self, session_id):
        session = self.repository.session(session_id)
        return self.repository.learner_attempts(session["student"])

    def focus_topic(self, session_id):
        question = self.current(session_id)
        practice = next((e["payload"] for e in self.repository.events(session_id, "practice_selected")
                         if e["payload"]["question_id"] == question["id"] and e["payload"].get("topic")), None)
        if practice and practice["topic"] in understanding_topics(question):
            return practice["topic"]
        suggestion = self.intervention(session_id)
        return suggestion["topic"] if suggestion else question["topic"]

    def intervention(self, session_id):
        question = self.current(session_id)
        if not supports_understanding(question, self.bank_for(session_id)):
            return None
        attempt = next((a for a in self.repository.attempts(session_id) if a["question_id"] == question["id"]), None)
        if not attempt or attempt["correct"] is not False:
            return None
        history = self.history(session_id)
        for topic in understanding_topics(question):
            if repeated_errors(history, topic):
                recent = [a for a in history if topic in a.get("understanding_topics", [a["topic"]])][-5:]
                wrong = list({a["group"]: a for a in recent if a["correct"] is False}.values())
                return {"topic": topic, "wrong_count": len(wrong), "question_ids": [a["question_id"] for a in wrong],
                        "includes_previous_sessions": any(a["session_id"] != session_id for a in wrong)}
        return None

    def practice_candidates(self, session_id, topic):
        bank = self.bank_for(session_id)
        used = self.repository.seen_groups(self.repository.session(session_id)["student"])
        selected_ids = {q["id"] for q in bank.questions}
        in_session, outside = [], []
        for q in [*bank.questions, *bank.practice_questions]:
            if q["group"] in used or topic not in understanding_topics(q) or not supports_understanding(q, bank):
                continue
            # Reconfirmation needs an automatically gradable, different problem.
            if q.get("type") == "essay":
                continue
            used.add(q["group"])
            if q["id"] in selected_ids:
                in_session.append(q)
            else:
                outside.append(q)
        # Leave room for an optional recommendation even in a full session.
        limit = 8
        if outside:
            in_session = in_session[:limit - 1]
        return (in_session + outside)[:limit]

    def start_practice(self, session_id, check_id):
        check = self.repository.check(check_id)
        if check["session_id"] != session_id or check["status"] != "ok" or check["result"]["action"] != "practice_question":
            raise ValueError("이 학습에서 완료된 추천을 선택해 주세요.")
        bank = self.bank_for(session_id)
        question = next((q for q in [*bank.questions, *bank.practice_questions] if q["id"] == check["result"]["question_id"]), None)
        if question is None or (check.get("topic") or bank.question(check["question_id"])["topic"]) not in understanding_topics(question):
            raise ValueError("같은 토픽의 추천 문항을 확인하지 못했습니다.")
        self.repository.accept_practice(session_id, check_id, question)
        return question

    def next_question(self, session_id, question_id=None):
        session = self.repository.session(session_id)
        attempts = self.repository.attempts(session_id)
        if session["finished_at"] or not any(a["question_id"] == session["current_question"] for a in attempts):
            raise ValueError("현재 문제를 먼저 풀어 주세요.")
        candidates = available_questions(self.bank_for(session_id), attempts)
        target = next((q for q in candidates if question_id is None or q["id"] == question_id), None)
        if not target:
            raise ValueError("이번 학습에서 아직 풀지 않은 문항이 없습니다.")
        self.repository.move(session_id, target["id"])
        return target

    def submit_check(self, session_id, answer, prompt=None, trigger="requested", topic=None):
        session = self.repository.session(session_id)
        question = self.current(session_id)
        if session["finished_at"] or not any(a["question_id"] == question["id"] for a in self.repository.attempts(session_id)):
            raise ValueError("문제를 푼 뒤 이해 확인을 요청해 주세요.")
        if trigger not in {"requested", "repeated_errors", "followup"}:
            raise ValueError("이해 확인 요청을 확인해 주세요.")
        if not supports_understanding(question, self.bank_for(session_id)):
            raise ValueError("이 문항에는 AI 이해 확인에 필요한 개념 자료가 아직 연결되지 않았습니다.")
        topic = topic or self.focus_topic(session_id)
        if topic not in understanding_topics(question) or not materials_for(question, self.bank_for(session_id), topic):
            raise ValueError("이 문항에 자료가 연결된 토픽을 선택해 주세요.")
        return self.repository.submit_check(session_id, question["id"], prompt or check_prompt(question, topic), answer, trigger, topic)

    def context(self, check_id):
        check = self.repository.check(check_id)
        session_id = check["session_id"]
        bank = self.bank_for(session_id)
        question = bank.question(check["question_id"])
        topic = check.get("topic") or question["topic"]
        attempts = self.history(session_id)
        # Exclude attempts made after submission when a saved request is retried.
        attempts = [a for a in attempts if a["created_at"] <= check["created_at"]]
        prior = [c for c in self.repository.checks(session_id) if c["created_at"] < check["created_at"]
                 and (c.get("topic") or bank.question(c["question_id"])["topic"]) == topic]
        public = lambda q: {**{k: q[k] for k in ("id", "topic", "kind", "question", "choices")},
                            "understanding_topics": understanding_topics(q), "type": q.get("type", "single"),
                            "outside_selection": not any(item["id"] == q["id"] for item in bank.questions)}
        return {"question": question, "focus_topic": topic, "check_prompt": check["prompt"], "student_answer": check["answer"],
                "trigger": check["trigger"], "recent_attempts": [a for a in attempts if topic in a.get("understanding_topics", [a["topic"]])][-10:],
                "previous_checks": [{"answer": c["answer"], "prompt": c["prompt"],
                                      "feedback": c["result"]["feedback"] if c["result"] else None,
                                      "action": c["result"]["action"] if c["result"] else None} for c in prior[-4:]],
                "materials": [with_evidence_options(m) for m in materials_for(question, bank, topic)],
                "available_questions": [public(q) for q in self.practice_candidates(session_id, topic)]}

    def run_check(self, check_id, assessor=None):
        old = self.repository.check(check_id)
        if old["status"] == "ok" or not self.repository.claim_check(check_id):
            return self.repository.check(check_id)
        started = time.perf_counter()
        calls_before = getattr(assessor, "calls", 0)
        try:
            from app.services.understanding_agent import APIAssessor, run_understanding
            assessor = assessor or APIAssessor(Settings.from_env(root=self.root))
            result = run_understanding(self.context(check_id), assessor)
            result.update(seconds=round(time.perf_counter() - started, 3),
                          api_calls=getattr(assessor, "calls", 0) - calls_before, model=getattr(assessor, "model", "test-double"))
            self.repository.complete_check(check_id, result=result)
        except Exception as exc:
            error = safe_error(exc)
            if type(exc).__name__ == "UnderstandingEvidenceError":
                error = {"code": "unverified_output", "message": "학생 답변이나 자료와 맞지 않는 피드백이어서 표시하지 않았습니다. 다시 시도해 주세요.",
                         "validation_detail": str(exc)}
            self.repository.complete_check(check_id, error=error)
        self.repository.append(old["session_id"], "feedback_call", {"check_id": check_id,
                               "seconds": round(time.perf_counter() - started, 3),
                               "api_calls": getattr(assessor, "calls", 0) - calls_before,
                               "status": self.repository.check(check_id)["status"]})
        return self.repository.check(check_id)


def create_cbt(root=PROJECT_ROOT):
    return CBTService(CBTRepository(root / "data" / "students" / "cbt.sqlite3"), load_catalog(root), root)
