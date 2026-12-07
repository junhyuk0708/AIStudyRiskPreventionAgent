"""Behavioral checks for the coach loop. All learner data and API calls are isolated."""
from dataclasses import replace
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT, Settings
from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_materials import (PilotBank, load_catalog, materials_for, select_bank,
                                       supports_understanding, understanding_topics)
from tests.test_cbt_catalog import catalog
from tests.test_cbt_ui import button


@pytest.fixture
def coach(tmp_path):
    materials = [{"id": f"source-{topic}", "title": topic, "topics": [topic], "source": "fixture concept card",
                  "text": f"{topic}: the criterion is a provided label, not a numerical category code."}
                 for topic in ("labels", "regression", "unrelated")]
    questions = []
    for index, topics in enumerate((["labels"], ["regression", "labels"], ["labels"], ["unrelated"], ["labels"]), 1):
        questions.append({"id": str(index), "type": "essay" if index == 5 else "single", "chapter": "1-1",
                          "topic": topics[0], "topics": topics, "understanding_topics": topics,
                          "understanding_enabled": True, "material_ids": [f"source-{t}" for t in topics],
                          "kind": "definition", "group": f"distinct-{index}", "question": f"Fixture concept question {index}",
                          "choices": [] if index == 5 else ["with labels", "without labels"],
                          "answer": ["fixture model answer"] if index == 5 else [0], "answer_index": 0,
                          "explanation": "Compare whether a correct label is provided.", "source": "test fixture"})
    bank = PilotBank("coach-fixture-v1", "Test fixture", questions, materials)
    return CBTService(CBTRepository(tmp_path / "cbt.sqlite3"), bank, tmp_path)


def assess(ctx, action="ask_followup", observation="needs_clarification", target=None):
    material = ctx["materials"][0]
    return {"student_quote": ctx["student_answer"], "observation": observation,
            "feedback": "라벨이 있는지 구분한 기준을 확인해 봐요.", "reason": "설명한 기준을 다른 문제에서도 확인하기 위해서예요.",
            "action": action, "material_id": material["id"], "evidence_id": material["evidence_options"][0]["id"],
            "question_id": (target or ctx["available_questions"][0]["id"]) if action == "practice_question" else "",
            "followup_question": "정답 라벨이 주어져 있나요?" if action in {"ask_followup", "review_material"} else ""}


def start(coach, ids, student="learner", wrong=True):
    bank = replace(select_bank(coach.bank), questions=[coach.bank.question(qid) for qid in ids])
    sid = coach.repository.start(student, bank)
    coach.answer(sid, ids[0], int(wrong))
    return sid


def test_catalog_links_only_existing_cards_without_needing_precision_markdown(tmp_path, catalog):
    import json
    path = next((tmp_path / "ChatGPT_result").glob("*684*"))
    content = path.read_text(encoding="utf-8")
    content = content.replace('"concepts": []', '"concepts": ' + json.dumps([
        {"topic": "Tool", "core": "도구는 모델 외부의 기능을 실행해 작업 결과를 얻는 데 사용합니다.", "points": ["필요한 도구를 선택해 호출합니다."]}], ensure_ascii=False))
    path.write_text(content, encoding="utf-8")
    bank = load_catalog(tmp_path)
    assert supports_understanding(bank.question("1"), bank)
    assert understanding_topics(bank.question("1")) == ["Tool"]
    assert bank.question("1")["topics"] == ["Agent", "Tool"]
    assert not supports_understanding(bank.question("499"), bank)
    assert not supports_understanding(bank.question("2"), bank)
    assert [q["id"] for q in select_bank(bank, coach_only=True).questions] == ["1"]
    assert all(m["topics"] == ["Tool"] for m in materials_for(bank.question("1"), bank))


def test_repeated_errors_across_sessions_use_shared_topics_and_student_boundary(coach):
    first = start(coach, ["1"])
    coach.repository.finish(first)
    second = start(coach, ["2"])
    suggestion = coach.intervention(second)
    assert suggestion["topic"] == "labels"  # Secondary topic of question 2.
    assert suggestion["includes_previous_sessions"]
    assert suggestion["wrong_count"] == 2
    assert not coach.repository.checks(second)  # Suggestions never invoke an API.
    other = start(coach, ["2"], student="different learner")
    assert coach.intervention(other) is None
    repeated_same = start(coach, ["1"], student="same question only")
    coach.repository.finish(repeated_same)
    assert coach.intervention(start(coach, ["1"], student="same question only")) is None
    assert coach.intervention(start(coach, ["2"], wrong=False)) is None


def test_focus_topic_limits_sources_and_filters_history_and_candidates(coach):
    start(coach, ["1"])
    sid = start(coach, ["2"])
    cid = coach.submit_check(sid, "라벨이 주어지는지가 기준이에요", topic="labels")
    ctx = coach.context(cid)
    assert ctx["focus_topic"] == "labels"
    assert [m["id"] for m in ctx["materials"]] == ["source-labels"]
    assert [a["question_id"] for a in ctx["recent_attempts"]] == ["1", "2"]
    assert [q["id"] for q in ctx["available_questions"]] == ["3"]  # Excludes unrelated, essay and prior exposure.
    assert ctx["available_questions"][0]["outside_selection"]
    assert not {"answer", "answer_index", "explanation"} & ctx["available_questions"][0].keys()
    with pytest.raises(ValueError):
        coach.submit_check(sid, "설명", topic="unrelated")
    result = coach.run_check(cid, lambda c: assess(c, "practice_question", "criterion_explained"))
    assert result["status"] == "ok"
    assert result["result"]["next_question"]["id"] == "3"


def test_accepting_practice_adds_one_question_and_records_outcome_after_restart(coach):
    sid = start(coach, ["1"])
    first = coach.submit_check(sid, "공식만 외웠어요")
    coach.run_check(first, assess)
    cid = coach.submit_check(sid, "정답 라벨이 있는지를 기준으로 구분했어요", trigger="followup")
    coach.run_check(cid, lambda c: assess(c, "practice_question", "criterion_explained", "3"))
    assert len(coach.bank_for(sid).questions) == 1  # No mutation until the student accepts.
    coach.start_practice(sid, cid)
    coach.start_practice(sid, cid)
    assert len(coach.bank_for(sid).questions) == 2
    restored = CBTService(CBTRepository(coach.repository.path), coach.bank, coach.root)
    assert restored.current(sid)["id"] == "3"
    restored.answer(sid, "3", 1)
    restored.answer(sid, "3", 0)  # A duplicate click cannot replace the recorded outcome.
    events = restored.repository.events(sid, "practice_result")
    assert len(events) == 1
    assert events[0]["payload"]["correct"] is False
    assert events[0]["payload"]["from_question_id"] == "1"
    followup = restored.submit_check(sid, "이번 문제에서는 어떤 라벨인지 헷갈려요")
    ctx = restored.context(followup)
    assert len(ctx["previous_checks"]) == 2
    assert ctx["recent_attempts"][-1]["correct"] is False
    assert len(restored.repository.events(sid, "practice_selected")) == 1


@pytest.mark.parametrize(("ids", "target"), [(["1"], "2"), (["1", "3"], "3"), (["4"], None)])
def test_understood_reply_offers_an_available_question_before_changing_scope(coach, ids, target):
    sid = start(coach, ids, wrong=False)
    cid = coach.submit_check(sid, "라벨이 있는지를 기준으로 판단했어요.")
    result = coach.run_check(cid, lambda ctx: assess(ctx, "return_to_cbt", "criterion_explained"))["result"]
    assert [q["id"] for q in coach.bank_for(sid).questions] == ids
    assert coach.current(sid)["id"] == ids[0]
    assert not coach.repository.events(sid, "practice_selected")
    if target is None:
        assert result["action"] == "return_to_cbt" and result["next_question"] is None
        return
    assert result["action"] == "practice_question" and result["question_id"] == target
    assert result["next_question"]["outside_selection"] == (target not in ids)
    coach.start_practice(sid, cid)
    coach.start_practice(sid, cid)
    expected = ids if target in ids else [*ids, target]
    assert [q["id"] for q in coach.bank_for(sid).questions] == expected
    assert coach.current(sid)["id"] == target
    assert len(coach.repository.events(sid, "practice_selected")) == 1


def test_full_candidate_window_preserves_an_out_of_scope_choice(coach):
    template = coach.bank.question("1")
    extras = [{**template, "id": str(i), "group": f"distinct-{i}"} for i in range(10, 19)]
    bank = replace(coach.bank, questions=[*coach.bank.questions, *extras])
    service = CBTService(coach.repository, bank, coach.root)
    ids = ["1", *[q["id"] for q in extras]]
    sid = start(service, ids)
    candidates = service.practice_candidates(sid, "labels")
    assert len(candidates) == 8
    assert len({q["group"] for q in candidates}) == 8
    assert any(q["id"] in ids for q in candidates)
    assert any(q["id"] not in ids for q in candidates)
    assert "1" not in [q["id"] for q in candidates]


def test_rejects_cross_session_stale_or_now_seen_recommendations(coach):
    sid = start(coach, ["1", "2"])
    cid = coach.submit_check(sid, "라벨로 구분했어요")
    coach.run_check(cid, lambda c: assess(c, "practice_question", "criterion_explained", "3"))
    other = start(coach, ["4"], student="other learner")
    with pytest.raises(ValueError):
        coach.start_practice(other, cid)
    start(coach, ["3"])  # Another tab has already answered the recommendation.
    with pytest.raises(ValueError):
        coach.start_practice(sid, cid)
    coach.next_question(sid)
    with pytest.raises(ValueError):
        coach.start_practice(sid, cid)
    assert len(coach.bank_for(sid).questions) == 2


def test_recommended_problem_keeps_the_focus_even_when_it_is_a_secondary_topic(coach):
    sid = start(coach, ["1"], wrong=False)
    cid = coach.submit_check(sid, "라벨 유무가 기준이에요")
    coach.run_check(cid, lambda c: assess(c, "practice_question", "criterion_explained", "2"))
    coach.start_practice(sid, cid)
    coach.answer(sid, "2", 0)
    assert coach.current(sid)["topic"] == "regression"
    assert coach.focus_topic(sid) == "labels"
    followup = coach.submit_check(sid, "이번에도 라벨을 기준으로 판단했어요")
    assert coach.context(followup)["focus_topic"] == "labels"
    assert len(coach.context(followup)["previous_checks"]) == 1


def test_api_input_contains_display_answers_instead_of_internal_indices(coach):
    from app.services.understanding_agent import assessment_payload
    sid = start(coach, ["1"])
    cid = coach.submit_check(sid, "차이를 모르겠어요")
    payload = assessment_payload(coach.context(cid))
    assert "answer_index" not in payload["question"]
    assert "answer" not in payload["question"]
    assert payload["question"]["prepared_answer"].startswith("1번")
    assert payload["recent_attempts"][0]["selected_text"] == "without labels"
    assert "selected" not in payload["recent_attempts"][0]


def test_essay_does_not_count_as_wrong_but_can_request_explanation_feedback(coach):
    sid = coach.repository.start("learner", replace(coach.bank, questions=[coach.bank.question("5")]))
    assert coach.answer(sid, "5", "my own answer")["correct"] is None
    assert coach.intervention(sid) is None
    cid = coach.submit_check(sid, "이렇게 분류한 근거가 헷갈려요")
    assert coach.run_check(cid, assess)["status"] == "ok"


def test_old_database_migrates_without_changing_saved_checks_or_attempts(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("""CREATE TABLE cbt_checks (id TEXT PRIMARY KEY, session_id TEXT, created_at TEXT,
            question_id TEXT, prompt TEXT, answer TEXT, trigger TEXT, status TEXT, started_at TEXT, result TEXT, error TEXT)""")
        db.execute("INSERT INTO cbt_checks VALUES ('old','sid','2020','q','original prompt','original answer','requested','pending',NULL,NULL,NULL)")
    repo = CBTRepository(db_path)
    assert repo.check("old")["topic"] is None
    assert repo.check("old")["answer"] == "original answer"
    assert CBTRepository(db_path).check("old")["status"] == "pending"


def test_ui_coach_default_and_reconfirmation_report(monkeypatch, coach):
    import app.cbt_ui
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: coach)
    monkeypatch.setattr(Settings, "from_env", lambda **kwargs: Settings(mode="api", api_key="test-only"))
    original_run = coach.run_check
    monkeypatch.setattr(coach, "run_check", lambda cid: original_run(cid, lambda c: assess(c, "practice_question", "criterion_explained", "3")))
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20).run()
    assert ui.checkbox(key="cbt_coach_only").value is True
    next(n for n in ui.number_input if n.label == "이번에 풀 문항 수").set_value(1).run()
    button(ui, "CBT 학습 시작").click().run()
    sid = ui.session_state["cbt_session"]
    ui.radio[0].set_value(1).run()
    button(ui, "답안 제출").click().run()
    assert not coach.repository.checks(sid)
    button(ui, "이해 확인하기").click().run()
    ui.text_area[0].set_value("정답 라벨이 있는지를 기준으로 판단했어요").run()
    button(ui, "설명 보내고 피드백 받기").click().run()
    assert any("1문항이 추가" in c.value for c in ui.caption)
    assert any(m.value == "Fixture concept question 3" for m in ui.markdown)
    assert [q["id"] for q in coach.bank_for(sid).questions] == ["1"]
    assert not coach.repository.events(sid, "practice_selected")
    button(ui, "추천 문제 풀기").click().run()
    assert coach.current(sid)["id"] == "3"
    ui.radio[0].set_value(0).run()
    button(ui, "답안 제출").click().run()
    button(ui, "학습 기록 보기").click().run()
    assert not ui.exception
    assert any(s.value == "피드백 뒤 다른 문제로 확인" for s in ui.subheader)
    assert coach.repository.events(sid, "practice_result")[0]["payload"]["correct"]


def test_ui_repeat_intervention_opens_question_automatically_and_stays_dismissed(monkeypatch, coach):
    import app.cbt_ui
    start(coach, ["1"])
    sid = start(coach, ["2"])
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: coach)
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    ui.session_state["cbt_session"] = sid
    ui.run()
    assert any("이전 학습을 포함해" in i.value for i in ui.info)
    assert not coach.repository.checks(sid)
    assert button(ui, "이해 확인하기").disabled
    assert any(t.label == "판단 근거를 한두 문장으로 적어 주세요" for t in ui.text_area)
    assert ui.selectbox(key=f"check-topic:{sid}:2").value == "labels"
    ui.run()
    opened = coach.repository.events(sid, "check_opened")
    assert len(opened) == 1 and opened[0]["payload"]["automatic"] is True
    assert not coach.repository.events(sid, "feedback_call")
    button(ui, "이해 확인 닫고 계속 풀기").click().run()
    assert not any("이전 학습을 포함해" in i.value for i in ui.info)
    assert not ui.exception
    restored = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    restored.session_state["cbt_session"] = sid
    restored.run()
    assert not any(t.label == "판단 근거를 한두 문장으로 적어 주세요" for t in restored.text_area)
    assert not button(restored, "이해 확인하기").disabled
    button(restored, "이해 확인하기").click().run()
    assert any(t.label == "판단 근거를 한두 문장으로 적어 주세요" for t in restored.text_area)


def test_auto_intervention_submits_feedback_only_after_student_explanation(monkeypatch, coach):
    import app.cbt_ui
    start(coach, ["1"])
    sid = start(coach, ["2"])
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: coach)
    monkeypatch.setattr(Settings, "from_env", lambda **kwargs: Settings(mode="api", api_key="test-only"))
    original_run = coach.run_check
    monkeypatch.setattr(coach, "run_check", lambda cid: original_run(cid, assess))
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    ui.session_state["cbt_session"] = sid
    ui.run()
    assert not coach.repository.checks(sid)
    ui.text_area[0].set_value("라벨이 주어지는지 헷갈렸어요").run()
    button(ui, "설명 보내고 피드백 받기").click().run()
    assert not ui.exception
    checks = coach.repository.checks(sid)
    assert len(checks) == 1 and checks[0]["status"] == "ok"
    assert checks[0]["trigger"] == "repeated_errors" and checks[0]["topic"] == "labels"
    assert len(coach.repository.events(sid, "feedback_call")) == 1


def test_auto_intervention_can_be_skipped_without_calling_ai(monkeypatch, coach):
    import app.cbt_ui
    start(coach, ["1"])
    sid = start(coach, ["2", "3"])
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: coach)
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    ui.session_state["cbt_session"] = sid
    ui.run()
    button(ui, "다음 문제").click().run()
    assert not ui.exception
    assert coach.current(sid)["id"] == "3"
    assert not coach.repository.checks(sid)
    assert not coach.repository.events(sid, "feedback_call")
    assert coach.repository.events(sid, "check_dismissed")[-1]["payload"]["reason"] == "next_question"
