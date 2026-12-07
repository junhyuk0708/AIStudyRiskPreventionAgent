"""A bounded LangGraph decision loop: interpret a reply, choose a tool, observe on the next turn."""
import json
from pathlib import Path
import re
import time
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.services.api_connection import chat_client
from app.services.cbt_grading import answer_text


class UnderstandingEvidenceError(ValueError):
    pass


class UnderstandingDecision(BaseModel):
    student_quote: str = Field(min_length=1, max_length=1500)
    observation: Literal["criterion_explained", "needs_clarification", "concept_confusion", "calculation_check"]
    feedback: str = Field(min_length=1, max_length=700)
    reason: str = Field(min_length=1, max_length=300)
    action: Literal["ask_followup", "review_material", "practice_question", "return_to_cbt"]
    material_id: str
    evidence_id: str = Field(description="선택 material의 evidence_options 중 하나의 id를 그대로 반환한다. 인용문 자체를 생성하지 않는다.")
    question_id: str
    followup_question: str = Field(max_length=350)


def validate_decision(value, context):
    draft = UnderstandingDecision.model_validate(value)
    normalized = lambda text: re.sub(r"\s+", " ", text).strip()
    if not normalized(draft.student_quote) or normalized(draft.student_quote) not in normalized(context["student_answer"]):
        raise UnderstandingEvidenceError("학생 답변의 인용을 확인하지 못했습니다.")
    material = next((m for m in context["materials"] if m["id"] == draft.material_id), None)
    evidence = next((e for e in material["evidence_options"] if e["id"] == draft.evidence_id), None) if material else None
    if not evidence or not normalized(evidence["text"]) or normalized(evidence["text"]) not in normalized(material["text"]):
        raise UnderstandingEvidenceError("선택 자료의 인용을 확인하지 못했습니다.")
    topic = context.get("focus_topic", context["question"]["topic"])
    available = [q for q in context["available_questions"] if topic in q.get("understanding_topics", [q["topic"]])]
    if draft.action == "practice_question":
        if not any(q["id"] == draft.question_id for q in available):
            raise UnderstandingEvidenceError("같은 토픽의 미풀이 문항을 확인하지 못했습니다.")
        if draft.observation != "criterion_explained":
            raise UnderstandingEvidenceError("추가 확인이 필요한 답변을 적용 완료로 처리할 수 없습니다.")
    elif draft.question_id:
        raise UnderstandingEvidenceError("실행할 행동과 문항 선택이 일치하지 않습니다.")
    if draft.action in {"ask_followup", "review_material"} and not draft.followup_question.strip():
        raise UnderstandingEvidenceError("다음 확인 질문이 없습니다.")
    if draft.action not in {"ask_followup", "review_material"} and draft.followup_question:
        raise UnderstandingEvidenceError("실행할 행동과 확인 질문이 일치하지 않습니다.")
    decision = {**draft.model_dump(), "evidence_quote": evidence["text"]}
    if draft.action == "return_to_cbt" and draft.observation == "criterion_explained" and available:
        # Offering a question does not change the session. Only start_practice accepts it.
        question = next((q for q in available if q.get("kind") == "calculation"), available[0])
        decision.update(action="practice_question", question_id=question["id"],
                        feedback="판단 기준을 설명했어요. 다른 문제에서도 그 기준을 적용해 볼까요?",
                        reason="같은 개념의 미풀이 문항이 있어 설명한 기준을 적용해 볼 수 있어요.")
    return decision


def assessment_payload(context):
    """Send displayed answers, never the internal zero-based grading indices."""
    question = context["question"]
    return {**context,
            "question": {**{k: v for k, v in question.items() if k not in {"answer", "answer_index", "material_ids"}},
                         "choices": [f"{i + 1}. {choice}" for i, choice in enumerate(question["choices"])],
                         "prepared_answer": answer_text(question)},
            "recent_attempts": [{k: v for k, v in a.items() if k != "selected"} for a in context["recent_attempts"]],
            "materials": [{k: m[k] for k in ("id", "title", "evidence_options")} for m in context["materials"]]}


class APIAssessor:
    def __init__(self, settings):
        if settings.mode != "api":
            raise ValueError("AI 이해 확인은 API 모드에서 사용할 수 있습니다.")
        self.calls = 0
        self.model = settings.model
        self.chain = chat_client(settings, timeout=45, max_retries=0).with_structured_output(
            UnderstandingDecision, method=settings.structured_output_method)

    def __call__(self, context):
        prompt = (Path(__file__).resolve().parents[1] / "understanding_prompt.txt").read_text(encoding="utf-8")
        self.calls += 1
        payload = assessment_payload(context)
        return self.chain.invoke([SystemMessage(content=prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))])


class CheckState(TypedDict, total=False):
    context: dict
    decision: dict
    result: dict
    trace: list[dict]


def run_understanding(context, assessor):
    def read_context(state):
        return {"trace": [{"node": "read_history", "attempts": len(state["context"]["recent_attempts"]),
                           "previous_checks": len(state["context"]["previous_checks"])}]}

    def assess(state):
        started = time.perf_counter()
        decision = validate_decision(assessor(state["context"]), state["context"])
        return {"decision": decision, "trace": [*state["trace"], {"node": "assess_reply", "action": decision["action"],
                                                                 "seconds": round(time.perf_counter() - started, 3)}]}

    def execute(state):
        decision, ctx = state["decision"], state["context"]
        material = next(m for m in ctx["materials"] if m["id"] == decision["material_id"])
        question = next((q for q in ctx["available_questions"] if q["id"] == decision["question_id"]), None)
        trace = [*state["trace"], {"node": decision["action"], "material_id": material["id"],
                                   "question_id": decision["question_id"]}]
        return {"result": {**decision, "material": material, "next_question": question, "trace": trace}, "trace": trace}

    graph = StateGraph(CheckState)
    graph.add_node("read_history", read_context)
    graph.add_node("assess_reply", assess)
    for action in ("ask_followup", "review_material", "practice_question", "return_to_cbt"):
        graph.add_node(action, execute)
        graph.add_edge(action, END)
    graph.add_edge(START, "read_history")
    graph.add_edge("read_history", "assess_reply")
    graph.add_conditional_edges("assess_reply", lambda s: s["decision"]["action"],
                               {a: a for a in ("ask_followup", "review_material", "practice_question", "return_to_cbt")})
    return graph.compile().invoke({"context": context})["result"]
