from unittest.mock import Mock
import json

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.services.content import ContentService, QuizDraft, EvidenceError, QuestionExhaustedError, ExplanationDraft, GroundedStatement
from app.services.rag import infer_topic


def test_specific_topic_wins_over_generic_chapter_header():
    assert infer_topic("디코딩 Decoding 디코딩 알고리즘 Top-K Sampling 샘플링") == "top_k_top_p"


def test_api_quiz_schema_and_grounding_guards(questions):
    service = ContentService(Settings(), questions)
    source = {"source": "lesson.md", "page": 0, "source_kind": "lecture", "text": "RLHF는 사람의 선호를 반영하여 응답을 조정하는 방법이다."}
    draft = QuizDraft(question="RLHF가 반영하는 피드백은 무엇인가?", choices=["사람의 선호", "온도", "파일 크기", "줄 번호"],
                      answer_index=0, explanation=source["text"], source_index=0, evidence_quote=source["text"])
    service.llm = Mock()
    service.llm.with_structured_output.return_value.invoke.return_value = draft
    question = service.quiz("rlhf", "basic", [source], [], [])
    assert question["source_grounded"]
    assert question["source"]["source"] == "lesson.md"
    with pytest.raises(QuestionExhaustedError):
        service.quiz("rlhf", "basic", [source], [question], [question["id"]])
    draft.evidence_quote = "これは存在しない架空の資料です。"
    with pytest.raises(EvidenceError):
        service.quiz("rlhf", "basic", [source], [], [])


def test_invalid_generated_choices_are_rejected():
    with pytest.raises(ValidationError):
        QuizDraft(question="서로 다른 정답 후보를 선택하시오", choices=["same"] * 4, answer_index=0,
                  explanation="잘못된 중복 보기", source_index=0, evidence_quote="출처 확인용 문장입니다.")


def test_no_evidence_never_becomes_grounded(questions):
    service = ContentService(Settings(), questions)
    assert not service.explain("rlhf", [])["source_grounded"]
    with pytest.raises(EvidenceError):
        service.quiz("rlhf", "basic", [], [], [])


def test_secret_is_not_in_settings_repr():
    assert "private-test-value" not in repr(Settings(api_key="private-test-value"))


def test_every_explanation_statement_has_validated_citation(questions):
    service = ContentService(Settings(), questions)
    docs = [{"source": "lesson.pdf", "page": 7, "source_kind": "lecture", "text": "Top-K는 확률이 높은 K개를 선택한다. Top-P는 누적 확률 기준으로 후보를 정한다. 후보 수는 분포에 따라 달라진다."}]
    quotes = ["Top-K는 확률이 높은 K개를 선택한다.", "Top-P는 누적 확률 기준으로 후보를 정한다.", "후보 수는 분포에 따라 달라진다."]
    draft = ExplanationDraft(statements=[GroundedStatement(text=q, source_index=0, evidence_quote=q) for q in quotes])
    service.llm = Mock()
    service.llm.with_structured_output.return_value.invoke.return_value = draft
    result = service.explain("top_k_top_p", docs)
    assert len(result["citations"]) == 3
    assert all(c["page"] == 7 for c in result["citations"])
    draft.statements[1].evidence_quote = "검색 자료에는 없는 문장입니다."
    with pytest.raises(EvidenceError):
        service.explain("top_k_top_p", docs)


def test_wrong_citation_can_be_repaired_once(questions):
    service = ContentService(Settings(), questions)
    quote = "RLHF는 사람의 선호를 반영하여 응답을 조정한다."
    docs = [{"source": "lecture.md", "page": 0, "source_kind": "lecture", "text": quote}]
    valid = ExplanationDraft(statements=[GroundedStatement(text=quote, source_index=0, evidence_quote=quote) for _ in range(3)])
    invalid = valid.model_copy(deep=True)
    invalid.statements[0].source_index = 99
    service.llm = Mock()
    caller = service.llm.with_structured_output.return_value.invoke
    caller.side_effect = [invalid, valid]
    assert service.explain("rlhf", docs)["source_grounded"]
    assert caller.call_count == 2


def test_mentioning_sampling_names_is_not_enough_to_invent_a_comparison(questions):
    service = ContentService(Settings(), questions)
    docs = [{"source": "partial.md", "page": 0, "text": "Top-K와 Top-P는 다음 시간에 배우는 학습 주제이다."}]
    assert "| 비교 |" not in service.explain("top_k_top_p", docs)["text"]


def test_wrong_analysis_uses_choice_text_without_ambiguous_zero_based_numbers(questions):
    service = ContentService(Settings(), questions)
    question = questions[0]
    correct = question["answer_index"]
    selected = (correct + 1) % 4
    service.llm = Mock()
    caller = service.llm.with_structured_output.return_value.invoke
    caller.return_value = {"error_type": "concept_confusion", "reason": "선택한 보기와 정답의 차이를 확인하세요.", "recommended_action": "정답 근거를 복습하세요."}
    service.analyze_wrong(question, {"selected_index": selected, "answer_index": correct, "explanation": question["explanation"]}, [])
    payload = json.loads(caller.call_args.args[0][1].content)
    assert payload["selected_choice"] == question["choices"][selected]
    assert payload["correct_choice"] == question["choices"][correct]
    assert "answer_index" not in payload["question"]
    assert "selected_index" not in payload and "grade" not in payload
