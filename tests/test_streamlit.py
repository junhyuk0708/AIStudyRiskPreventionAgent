from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT


def test_streamlit_answer_and_report(monkeypatch, agent):
    monkeypatch.setattr("app.graph.create_agent", lambda settings: agent)
    ui = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=20).run()
    ui.selectbox(key="study_mode_ui").select("기존 Agent 실험").run()
    assert not ui.exception
    next(b for b in ui.button if b.label == "진단하고 학습 시작").click().run()
    assert not ui.exception
    state = agent.state(ui.session_state["thread"])
    wrong = (state["current_question"]["answer_index"] + 1) % 4
    ui.radio[0].set_value(wrong).run()
    next(b for b in ui.button if b.label == "답안 제출").click().run()
    assert not ui.exception
    assert agent.state(ui.session_state["thread"])["wrong_count"] == 1
    next(b for b in ui.button if b.label == "여기까지 학습하고 리포트 보기").click().run()
    assert not ui.exception
    assert agent.state(ui.session_state["thread"])["session_completed"]
