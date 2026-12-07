import json

import pytest
from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT
from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_grading import grade_answer
from app.services.cbt_materials import (filter_questions, load_catalog, question_topics, repeated_errors,
                                      select_bank, supports_understanding)


@pytest.fixture
def catalog(tmp_path):
    source = [
        {"id": 1, "chapter": "4-2", "type": "single", "choices": ["A", "B", "C", "D", "E"], "answer": [4]},
        {"id": 2, "chapter": "4-2", "type": "multi", "choices": ["A", "B", "C", "D"], "answer": [1, 3]},
        {"id": 3, "chapter": "3-1", "type": "order", "choices": ["A", "B", "C"], "answer": [2, 0, 1]},
        {"id": 4, "chapter": "5-2", "type": "short", "choices": [], "answer": ["O"]},
        {"id": 5, "chapter": "4-1", "type": "essay", "choices": [], "answer": ["모범답안 예시"]},
        {"id": 499, "chapter": "1-1", "type": "single", "choices": ["A", "B", "C", "D"], "answer": [1]},
        {"id": 544, "chapter": "1-2", "type": "single", "choices": ["A", "B", "C", "D"], "answer": [1]},
    ]
    for q in source:
        q.update(question=f"개발용 문항 {q['id']}", explanation="준비된 해설 예시", source="test-fixture")
    topics = ["Agent", "Tool", "재현율 계산"]
    related = [{**source[0], "matchedTopics": ["Agent", "Tool"]},
               {**source[5], "matchedTopics": ["재현율 계산"]}, {**source[6], "matchedTopics": ["재현율 계산"]}]
    folder = tmp_path / "ChatGPT_result"
    folder.mkdir()
    payload = "const DATA = " + json.dumps({"questions": source, "topics": topics, "concepts": []}, ensure_ascii=False)
    payload += "; const RELATED = " + json.dumps({"questions": related, "topics": topics}, ensure_ascii=False) + ";"
    (folder / "원본684.html").write_text(payload, encoding="utf-8")
    return load_catalog(tmp_path)


def test_catalog_preserves_all_types_and_does_not_invent_topic_links(catalog):
    assert len(catalog.questions) == 7
    assert {q["type"] for q in catalog.questions} == {"single", "multi", "order", "short", "essay"}
    assert question_topics(catalog.question("1")) == ["Agent", "Tool"]
    assert question_topics(catalog.question("2")) == []
    assert len(filter_questions(catalog, chapter="4-2")) == 2
    assert [q["id"] for q in filter_questions(catalog, topic="Tool")] == ["1"]
    assert filter_questions(catalog, types=[]) == []
    assert not supports_understanding(catalog.question("499"), catalog)  # No reference Markdown in this fixture.


def test_selection_deduplicates_before_limiting_and_preserves_original_order(catalog):
    chosen = select_bank(catalog, count=50)
    assert [q["id"] for q in chosen.questions] == ["1", "2", "3", "4", "5", "499"]
    assert len(catalog.questions) == 7
    assert [q["id"] for q in select_bank(catalog, topic="재현율 계산", count=2).questions] == ["499"]
    with pytest.raises(ValueError):
        select_bank(catalog, types=[], count=20)
    with pytest.raises(ValueError):
        select_bank(catalog, count=0)


def test_multiple_and_ordered_answers_are_not_single_choice_grades(catalog):
    multi = catalog.question("2")
    assert grade_answer(multi, [3, 1])["correct"]
    assert not grade_answer(multi, [1])["correct"]
    assert not grade_answer(multi, [1, 2, 3])["correct"]
    order = catalog.question("3")
    assert grade_answer(order, [2, 0, 1])["correct"]
    assert not grade_answer(order, [0, 1, 2])["correct"]
    for answer in ([2, 0], [2, 0, 0], [None, 0, 1], [True, 0, 2]):
        with pytest.raises(ValueError):
            grade_answer(order, answer)


def test_short_normalization_and_essay_remains_ungraded(catalog):
    assert grade_answer(catalog.question("4"), " ｏ ")["correct"]
    assert not grade_answer(catalog.question("4"), "X")["correct"]
    essay = grade_answer(catalog.question("5"), "학생이 실제로 작성한 답안")
    assert essay["correct"] is None and essay["grading"] == "self_review"
    assert not repeated_errors([{"topic": "topic", "group": str(i), "correct": None} for i in range(3)], "topic")


def test_history_exclusion_and_restoring_selected_range(tmp_path, catalog):
    repo = CBTRepository(tmp_path / "sessions.sqlite3")
    service = CBTService(repo, catalog, tmp_path)
    chosen = select_bank(catalog, chapter="4-2", count=2)
    sid = repo.start("learner", chosen)
    service.answer(sid, "1", 4)
    with pytest.raises(ValueError):
        service.submit_check(sid, "에이전트에 대한 내 설명")
    repo.finish(sid)
    restored = CBTService(CBTRepository(repo.path), catalog, tmp_path)
    assert len(restored.bank_for(sid).questions) == 2
    assert restored.repository.session(sid)["bank"]["selection"]["chapter"] == "4-2"
    remaining = select_bank(catalog, count=20, exclude_groups=repo.seen_groups("learner"))
    assert "1" not in [q["id"] for q in remaining.questions]
    assert not repo.seen_groups("another-learner")
    assert restored.repository.attempts(sid)[0]["correct"]


@pytest.mark.parametrize("kind", ["single", "multi", "order", "short", "essay"])
def test_each_type_can_be_answered_and_reported_in_ui(monkeypatch, tmp_path, catalog, kind):
    import app.cbt_ui

    service = CBTService(CBTRepository(tmp_path / "ui.sqlite3"), catalog, tmp_path)
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: service)
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20).run()
    ui.multiselect(key="cbt_types").set_value([kind]).run()
    next(b for b in ui.button if b.label == "CBT 학습 시작").click().run()
    assert not ui.exception
    sid = ui.session_state["cbt_session"]
    q = service.current(sid)
    if kind == "single":
        ui.radio[0].set_value(q["answer_index"]).run()
    elif kind == "multi":
        for index in q["answer"]:
            ui.checkbox(key=f"answer:{sid}:{q['id']}:{index}").check().run()
    elif kind == "order":
        for position, index in enumerate(q["answer"]):
            ui.selectbox(key=f"answer:{sid}:{q['id']}:{position}").select(index).run()
    elif kind == "short":
        ui.radio[0].set_value("O").run()
    else:
        next(t for t in ui.text_area if t.label == "내 답안").set_value("내가 작성한 설명").run()
    next(b for b in ui.button if b.label == "답안 제출").click().run()
    assert not ui.exception
    attempt = service.repository.attempts(sid)[0]
    assert attempt["correct"] is (None if kind == "essay" else True)
    assert service.repository.checks(sid) == []
    next(b for b in ui.button if b.label == "여기까지 학습하고 기록 보기").click().run()
    assert not ui.exception
