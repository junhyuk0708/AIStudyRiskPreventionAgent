import os
from dataclasses import replace

import pytest

from app.config import Settings
from app.services.content import ContentService
from app.graph import StudyAgent
from app.repositories.student_repository import SQLiteStudentRepository
from app.services.rag import MaterialIndex


@pytest.mark.integration
def test_live_embedding_generation_grading_and_report(tmp_path):
    if os.getenv("RUN_API_TESTS") != "1":
        pytest.skip("Set RUN_API_TESTS=1 to opt into live API usage")
    try:
        settings = Settings.from_env("api")
    except ValueError:
        pytest.skip("No OPENAI_API_KEY")
    settings = replace(settings, root=tmp_path, max_topic_attempts=1, max_session_topics=1)
    material = tmp_path / "lesson.md"
    material.write_text("Top-K는 확률이 높은 K개 토큰을 남긴다. Top-P는 확률 내림차순으로 누적 확률이 P 이상인 최소 후보 집합을 남긴다. Top-K는 후보 수가 고정되고 Top-P는 분포에 따라 후보 수가 달라진다.", encoding="utf-8")
    index = MaterialIndex(settings)
    index.build([material])
    agent = StudyAgent(settings, SQLiteStudentRepository(settings.database_path), index, ContentService(settings, []))
    thread, state = agent.start("integration", topic="top_k_top_p")
    quiz = state["current_question"]
    assert state["source_grounded"] and quiz and quiz["source_grounded"]
    state = agent.answer(thread, quiz["id"], str((quiz["answer_index"] + 1) % 4 + 1))
    assert state["report"]["evaluation"]["task_completion"]
    assert state["report"]["evaluation"]["failed_events"] == 0
