import json
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, TOPICS, DIFFICULTY_LEVELS
from app.prompts import GROUNDING_RULES, load_skill
from app.services.question_dedup import ensure_unique, fingerprint, DuplicateQuestionError
from app.services.rag import format_evidence, terms
from app.services.api_connection import chat_client


class EvidenceError(ValueError):
    pass


class QuestionExhaustedError(ValueError):
    pass


class QuizDraft(BaseModel):
    question: str = Field(min_length=8)
    choices: list[str] = Field(min_length=4, max_length=4,
                              description="학생에게 제시할 보기 문구만 작성한다. 괄호 안 해설, 출제 의도, 정답/오답 표시, 혼동한 설명 같은 힌트를 붙이지 않는다.")
    answer_index: int = Field(ge=0, le=3, strict=True)
    explanation: str = Field(min_length=5)
    source_index: int = Field(ge=0, strict=True)
    evidence_quote: str = Field(min_length=8)

    @field_validator("choices")
    @classmethod
    def unique_choices(cls, choices):
        choices = [choice.strip() for choice in choices]
        if any(not c for c in choices) or len(set(choices)) != 4:
            raise ValueError("Choices must be nonempty and distinct")
        return choices


class GroundedStatement(BaseModel):
    text: str = Field(min_length=8, description="설명할 핵심 문장 하나. 인용 번호는 작성하지 않는다.")
    source_index: int = Field(ge=0, strict=True)
    evidence_quote: str = Field(min_length=8)


class ExplanationDraft(BaseModel):
    statements: list[GroundedStatement] = Field(min_length=3, max_length=6,
                                               description="정의, 차이점, 예시를 순서대로 설명하고 각각 실제 자료의 인용문을 연결한다.")


class WrongAnalysis(BaseModel):
    error_type: Literal["concept_gap", "concept_confusion", "condition_missed", "calculation_error", "careless_mistake", "unknown"]
    reason: str = Field(description="선택한 보기와 정답의 차이를 설명한다. 보기 번호를 쓰지 말고 실제 보기 문구를 인용한다. 학생의 내적 원인을 확정하지 않는다.")
    recommended_action: str


def validate_evidence(docs: list[dict], index: int, quote: str) -> dict:
    normalized = lambda text: re.sub(r"\s+", " ", text).strip()
    if not docs or index >= len(docs) or index < 0 or len(quote.strip()) < 8 or normalized(quote) not in normalized(docs[index]["text"]):
        raise EvidenceError("검색 자료에서 인용 근거를 확인할 수 없습니다.")
    return {key: docs[index][key] for key in ("source", "page", "source_kind", "extraction") if key in docs[index]}


def public_question(question: dict | None) -> dict | None:
    if question is None:
        return None
    return {key: question[key] for key in ("id", "question", "choices", "topic", "difficulty", "requested_difficulty", "source_grounded") if key in question}


def load_questions(directory) -> list[dict]:
    result, ids = [], set()
    for path in sorted(directory.glob("*.json")):
        for q in json.loads(path.read_text(encoding="utf-8")):
            if q["id"] in ids:
                raise ValueError(f"Duplicate question ID in {path.name}")
            if q["topic"] not in TOPICS or q["difficulty"] not in DIFFICULTY_LEVELS:
                raise ValueError(f"Invalid question metadata in {path.name}")
            QuizDraft.model_validate({**q, "source_index": 0, "evidence_quote": q.get("evidence_quote") or q["explanation"]})
            ids.add(q["id"])
            result.append(q)
    return result


class ContentService:
    def __init__(self, settings: Settings, questions: list[dict]):
        self.settings = settings
        self.questions = questions
        self.llm = None
        if settings.mode == "api":
            self.llm = chat_client(settings)

    def _generate(self, schema, skill: str, payload: dict):
        chain = self.llm.with_structured_output(schema, method=self.settings.structured_output_method)
        response = chain.invoke([SystemMessage(content=GROUNDING_RULES + load_skill("exam-review") + "\n\n" + load_skill(skill)),
                                 HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
        return schema.model_validate(response)

    def explain(self, topic: str, docs: list[dict], analysis: dict | None = None, user_request: str = "", focus: str = "") -> dict:
        load_skill("concept-explanation")
        if not docs:
            return {"text": "관련 강의자료를 찾지 못했습니다. 이 개념을 설명할 근거가 부족합니다.", "source_grounded": False}
        if self.llm:
            payload = {
                "topic": topic, "materials": docs, "previous_wrong_analysis": analysis, "request": user_request, "review_focus": focus,
            }
            for attempt in range(2):
                draft = self._generate(ExplanationDraft, "concept-explanation", payload)
                try:
                    citations = [{**validate_evidence(docs, s.source_index, s.evidence_quote), "quote": s.evidence_quote}
                                 for s in draft.statements]
                    body = "\n\n".join(f"{s.text} [{i}]" for i, s in enumerate(draft.statements, 1))
                    sources = "\n".join(f"[{i}] {c['source']} · " + (f"{c['page']}쪽" if c["page"] else "페이지 없는 문서") for i, c in enumerate(citations, 1))
                    return {"text": body + "\n\n" + sources, "source_grounded": True, "citations": citations}
                except EvidenceError:
                    if attempt == 1:
                        raise
                    payload["correction"] = "인용문이 지정한 자료에 없습니다. 모든 문장의 source_index와 원문 그대로의 evidence_quote를 다시 확인하세요."
        # Offline mode deliberately shows extracts rather than impersonating LLM generation.
        supplement = next((doc for doc in docs[1:] if doc.get("source_kind") == "sample"), None)
        selected = [docs[0], supplement] if supplement else docs[:2]
        pieces = []
        for doc in selected:
            text = doc["text"]
            if doc.get("source_kind") == "question_bank":
                text = text.split("해설:", 1)[-1]
            sentences = re.split(r"(?<=[.!?。])\s+|\n", text)
            pieces.extend(s.strip() for s in sentences if len(s.strip()) > 15
                          and not re.match(r"^(?:#|출처\s*[:：]|〈?그림|I\s|\d+-\d+\.)", s.strip()))
        prefix = "직전 답안에서 헷갈린 기준을 다시 확인해 보세요.\n\n" if analysis else ""
        if analysis and focus and any(focus in doc["text"] for doc in docs):
            prefix += f"**먼저 이 기준만 기억해 보세요.** {focus}\n\n"
            pieces = [sentence for sentence in pieces if sentence != focus]
        body = "\n\n".join(pieces[:4])
        evidence = format_evidence(docs)
        if topic == "top_k_top_p" and "Top-K는 확률이 높은 상위 K개 토큰" in evidence and "Top-P는 확률 내림차순으로 누적 확률이 P 이상" in evidence:
            body += "\n\n| 비교 | Top-K | Top-P |\n|---|---|---|\n| 후보 기준 | 확률 상위 K개 | 누적 확률이 P 이상이 되는 최소 후보 집합 |\n| 후보 수 | K로 고정 | 분포에 따라 달라짐 |"
        sources = " / ".join(dict.fromkeys(f"{d['source']} · page {d['page']}" for d in selected))
        return {"text": f"{prefix}{body}\n\n출처: {sources}", "source_grounded": True}

    def quiz(self, topic: str, difficulty: str, docs: list[dict], used: list[dict], excluded: list[str], learning_goal: str = "") -> dict:
        load_skill("quiz-generation")
        if not docs:
            raise EvidenceError("검색 근거가 없어 출제를 중단합니다.")
        if self.llm:
            for _ in range(3):
                draft = self._generate(QuizDraft, "quiz-generation", {
                    "topic": topic, "difficulty": difficulty, "materials": docs,
                    "learning_goal": learning_goal,
                    "exclude_questions": [q["question"] for q in used if q.get("topic") == topic],
                    "previous_question": next((public_question(q) for q in reversed(used) if q.get("topic") == topic), None),
                })
                source = validate_evidence(docs, draft.source_index, draft.evidence_quote)
                question = {**draft.model_dump(exclude={"source_index"}), "topic": topic, "difficulty": difficulty,
                            "source": source, "source_grounded": True, "origin": "llm"}
                question["id"] = "generated-" + fingerprint(question)[:24]
                try:
                    ensure_unique(question, used, excluded)
                    return question
                except DuplicateQuestionError:
                    used = [*used, question]
            raise QuestionExhaustedError("서로 다른 문제를 생성하지 못했습니다.")
        level = DIFFICULTY_LEVELS.index(difficulty)
        candidates = [q for q in self.questions if q["topic"] == topic]
        def grounded(q):
            quote = q.get("evidence_quote") or q["explanation"]
            return any(quote.strip() in d["text"] for d in docs)
        goal_terms = set(terms(learning_goal))
        relevance = lambda q: len(goal_terms & set(terms(q["question"] + " " + q["explanation"])))
        candidates.sort(key=lambda q: (not grounded(q), -relevance(q), abs(DIFFICULTY_LEVELS.index(q["difficulty"]) - level), q.get("origin") != "seed", q["id"]))
        for question in candidates:
            try:
                ensure_unique(question, used, excluded)
            except DuplicateQuestionError:
                continue
            quote = question.get("evidence_quote") or question["explanation"]
            matched = [d for d in docs if quote.strip() in d["text"]]
            # A bank source is provenance; only a verified retrieved quote is grounding.
            return {**question, "requested_difficulty": difficulty, "source_grounded": bool(matched)}
        raise QuestionExhaustedError("아직 풀지 않은 문제가 부족합니다. 추가 문항이 필요합니다.")

    def analyze_wrong(self, question: dict, grade: dict, docs: list[dict]) -> dict:
        load_skill("wrong-answer-analysis")
        if self.llm:
            return self._generate(WrongAnalysis, "wrong-answer-analysis", {
                "question": public_question(question),
                "selected_choice": question["choices"][grade["selected_index"]],
                "correct_choice": question["choices"][grade["answer_index"]],
                "explanation": grade["explanation"], "materials": docs,
            }).model_dump()
        errors = question.get("distractor_errors", {})
        error = errors.get(str(grade["selected_index"]), "unknown")
        return WrongAnalysis(
            error_type=error,
            reason=f"선택한 보기 ‘{question['choices'][grade['selected_index']]}’를 정답의 기준과 비교해 보세요. 한 번의 선택만으로 원인을 확정할 수 없습니다.",
            recommended_action="해설에서 두 보기의 차이를 확인한 뒤 다른 문제를 풀어보세요.",
        ).model_dump()
