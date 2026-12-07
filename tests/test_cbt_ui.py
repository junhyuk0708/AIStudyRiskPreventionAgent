from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT, Settings
from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_materials import load_pilot
from tests.test_cbt import decision


def button(ui, label):
    return next(b for b in ui.button if b.label == label)


def test_cbt_default_fast_path_and_optional_feedback(monkeypatch, tmp_path):
    import app.cbt_ui

    service = CBTService(CBTRepository(tmp_path / "cbt.sqlite3"), load_pilot(tmp_path), tmp_path)
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: service)
    monkeypatch.setattr(Settings, "from_env", lambda **kwargs: Settings(mode="api", api_key="test-only"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Default CBT must not start the old graph or call an API")

    monkeypatch.setattr("app.graph.create_agent", forbidden)
    monkeypatch.setattr("app.services.api_connection.chat_client", forbidden)
    original_run = service.run_check
    monkeypatch.setattr(service, "run_check", lambda cid: original_run(cid, lambda ctx: decision(ctx, "practice_question", "criterion_explained")))
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20).run()
    assert not ui.exception
    button(ui, "CBT 학습 시작").click().run()
    sid = ui.session_state["cbt_session"]
    q = service.current(sid)
    ui.radio[0].set_value(q["answer_index"]).run()
    button(ui, "답안 제출").click().run()
    assert not ui.exception
    assert service.repository.attempts(sid)[0]["correct"]
    assert service.repository.checks(sid) == []
    button(ui, "이해 확인하기").click().run()
    ui.text_area[0].set_value("실제 양성 전체가 기준이고 놓친 FN도 포함해요").run()
    button(ui, "설명 보내고 피드백 받기").click().run()
    assert not ui.exception
    assert service.repository.checks(sid)[0]["status"] == "ok"
    button(ui, "추천 문제 풀기").click().run()
    assert not ui.exception
    assert service.current(sid)["kind"] == "calculation"
    button(ui, "여기까지 학습하고 기록 보기").click().run()
    assert not ui.exception
    assert service.repository.session(sid)["finished_at"]


def test_missing_api_key_does_not_block_cbt_and_reply_is_preserved_on_failure(monkeypatch, tmp_path):
    import app.cbt_ui

    service = CBTService(CBTRepository(tmp_path / "cbt.sqlite3"), load_pilot(tmp_path), tmp_path)
    monkeypatch.setattr(app.cbt_ui, "create_cbt", lambda: service)
    monkeypatch.setattr(Settings, "from_env", lambda **kwargs: Settings(mode="api", api_key="test-only"))
    original_run = service.run_check

    def failing(context):
        raise TimeoutError("private-response")

    monkeypatch.setattr(service, "run_check", lambda cid: original_run(cid, failing))
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20).run()
    button(ui, "CBT 학습 시작").click().run()
    ui.radio[0].set_value(0).run()
    button(ui, "답안 제출").click().run()
    button(ui, "이해 확인하기").click().run()
    ui.text_area[0].set_value("공식만 외웠어요").run()
    button(ui, "설명 보내고 피드백 받기").click().run()
    assert not ui.exception
    assert ui.text_area[0].value == "공식만 외웠어요"
    assert any("저장" in item.value for item in ui.info)
    monkeypatch.setattr(Settings, "from_env", lambda **kwargs: Settings())
    button(ui, "다음 문제").click().run()
    assert not ui.exception
    assert ui.radio
