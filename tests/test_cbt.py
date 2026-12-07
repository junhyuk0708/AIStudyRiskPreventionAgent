import json

import pytest

from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_materials import PilotBank, available_questions, load_pilot, read_json_constant, repeated_errors
from app.services.understanding_agent import UnderstandingEvidenceError, validate_decision


@pytest.fixture
def cbt(tmp_path):
    return CBTService(CBTRepository(tmp_path / "cbt.sqlite3"), load_pilot(tmp_path), tmp_path)


def begin(service, wrong=False):
    sid = service.repository.start("learner", service.bank)
    question = service.current(sid)
    service.answer(sid, question["id"], (question["answer_index"] + int(wrong)) % len(question["choices"]))
    return sid


def decision(context, action="ask_followup", observation="needs_clarification"):
    material = next(m for m in context["materials"] if m["id"] == "recall")
    return {"student_quote": context["student_answer"], "observation": observation,
            "feedback": "작성한 기준에서 분모가 어떤 집단인지 더 확인해 봐요.", "reason": "분모를 정한 이유를 확인하기 위해서예요.",
            "action": action, "material_id": material["id"], "evidence_id": material["evidence_options"][0]["id"],
            "question_id": context["available_questions"][0]["id"] if action == "practice_question" else "",
            "followup_question": "분모는 어떤 집단 전체인가요?" if action in {"ask_followup", "review_material"} else ""}


def test_fast_grading_is_idempotent_and_invalid_answers_do_not_count(cbt):
    sid = cbt.repository.start("learner", cbt.bank)
    q = cbt.current(sid)
    for bad in (None, True, -1, 4, "1"):
        with pytest.raises(ValueError):
            cbt.answer(sid, q["id"], bad)
    assert cbt.repository.attempts(sid) == []
    first = cbt.answer(sid, q["id"], q["answer_index"])
    assert first["correct"] and first["api_calls"] == 0
    assert cbt.answer(sid, q["id"], (q["answer_index"] + 1) % 4) == first
    assert len(cbt.repository.attempts(sid)) == 1
    assert not cbt.repository.checks(sid)


def test_repeated_errors_and_candidates_use_groups_not_ids(cbt):
    q = cbt.bank.questions[0]
    duplicate = {**q, "id": "duplicate"}
    bank = PilotBank(cbt.bank.version, cbt.bank.origin, [*cbt.bank.questions, duplicate], cbt.bank.materials)
    wrong = {"group": q["group"], "topic": q["topic"], "correct": False}
    assert not repeated_errors([wrong, wrong], q["topic"])
    assert repeated_errors([wrong, {**wrong, "group": "another"}], q["topic"])
    assert not any(item["id"] in {q["id"], "duplicate"} for item in available_questions(bank, [wrong]))


def test_failed_reply_survives_restart_and_successful_retry_is_not_recalled(cbt):
    sid = begin(cbt)
    check_id = cbt.submit_check(sid, "공식만 외웠어요")

    def failing(context):
        raise TimeoutError("SECRET_API_KEY_MUST_NOT_BE_LOGGED")

    result = cbt.run_check(check_id, failing)
    assert result["status"] == "error" and result["answer"] == "공식만 외웠어요"
    restored = CBTService(CBTRepository(cbt.repository.path), cbt.bank, cbt.root)
    success = restored.run_check(check_id, decision)
    assert success["status"] == "ok"
    assert restored.run_check(check_id, failing) == success
    exported = json.dumps(restored.repository.export(sid), ensure_ascii=False)
    assert "SECRET_API_KEY" not in exported
    assert len(restored.repository.events(sid, "feedback_call")) == 2


def test_revision_routes_to_existing_calculation_and_observes_the_next_result(cbt):
    sid = begin(cbt)
    first = cbt.submit_check(sid, "예측 양성이 기준이에요")
    assert cbt.run_check(first, lambda ctx: decision(ctx, "review_material", "concept_confusion"))["status"] == "ok"
    second = cbt.submit_check(sid, "실제 양성 전체이고 놓친 FN도 포함해요", "분모를 다시 설명해 주세요", "followup")
    result = cbt.run_check(second, lambda ctx: decision(ctx, "practice_question", "criterion_explained"))["result"]
    assert result["trace"][-1]["node"] == "practice_question"
    assert result["next_question"]["kind"] == "calculation"
    assert "answer_index" not in result["next_question"]
    assert len(cbt.context(second)["previous_checks"]) == 1
    q = cbt.next_question(sid, result["question_id"])
    cbt.answer(sid, q["id"], (q["answer_index"] + 1) % 4)
    third = cbt.submit_check(sid, "분모는 TP+FN이고 계산이 헷갈려요")
    assert cbt.context(third)["recent_attempts"][-1]["correct"] is False
    assert len(cbt.context(third)["previous_checks"]) == 2
    assert not cbt.context(third)["available_questions"]
    with pytest.raises(ValueError):
        cbt.next_question(sid, result["question_id"])


@pytest.mark.parametrize("override", [
    {"student_quote": "학생이 하지 않은 말"}, {"student_quote": " "},
    {"material_id": "missing"}, {"evidence_id": "없는 문장"}, {"evidence_id": "     "},
    {"action": "practice_question", "question_id": "already-seen", "followup_question": "", "observation": "criterion_explained"},
    {"action": "ask_followup", "followup_question": ""},
])
def test_rejects_ungrounded_or_unexecutable_decisions(cbt, override):
    sid = begin(cbt)
    check_id = cbt.submit_check(sid, "모르겠어요")
    context = cbt.context(check_id)
    with pytest.raises(UnderstandingEvidenceError):
        validate_decision({**decision(context), **override}, context)


def test_session_uses_material_snapshot_and_tracks_previous_exposure(cbt):
    sid = begin(cbt)
    original = cbt.current(sid)["question"]
    cbt.bank.questions[0]["question"] = "자료 파일을 나중에 수정함"
    assert cbt.current(sid)["question"] == original
    new_sid = cbt.repository.start("learner", cbt.bank)
    q = cbt.current(new_sid)
    result = cbt.answer(new_sid, q["id"], q["answer_index"])
    assert result["previously_seen"]


def test_html_data_is_decoded_without_executing_javascript_and_is_versioned(tmp_path, cbt):
    folder = tmp_path / "ChatGPT_result"
    folder.mkdir()
    source = []
    for q, qid in zip(cbt.bank.questions, (203, 499, 127, 218)):
        source.append({**q, "id": qid, "type": "single", "answer": [q["answer_index"]]})
    html = "const DATA = " + json.dumps({"questions": source}, ensure_ascii=False) + "; throw new Error('do not execute');"
    assert len(read_json_constant(html, "DATA")["questions"]) == 4
    (folder / "원본684.html").write_text(html, encoding="utf-8")
    md = folder / "1-1.md"
    md.write_text("\n".join(f"## {heading}\n{m['text']}" for heading, m in
                            zip(("6-1. 혼동행렬", "6-3. 정밀도", "6-4. 재현율", "13-5. 비교"), cbt.bank.materials)), encoding="utf-8")
    bank = load_pilot(tmp_path)
    assert [q["id"] for q in bank.questions] == ["203", "499", "127", "218"]
    assert bank.materials[0]["line_start"] == 1
    md.write_text(md.read_text(encoding="utf-8") + "\n수정", encoding="utf-8")
    assert load_pilot(tmp_path).version != bank.version
