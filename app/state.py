from typing import Annotated
import operator

from langgraph.graph import MessagesState


class StudyState(MessagesState):
    student_id: str
    session_id: str
    requested_topic: str | None
    user_request: str
    current_topic: str | None
    weak_topics: list[str]
    topic_queue: list[str]
    mastery_score: dict[str, float]
    initial_mastery: dict[str, float]
    risk_score: float
    initial_risk: float
    risk_details: dict
    recent_accuracy: float
    correct_count: int
    wrong_count: int
    attempt_count: int
    topic_attempts: dict[str, int]
    current_question: dict | None
    last_answer: str | None
    last_grade: dict | None
    last_analysis: dict | None
    wrong_history: list[dict]
    retrieved_docs: list[dict]
    explanation: str
    explanation_citations: list[dict]
    source_grounded: bool
    used_question_ids: list[str]
    used_questions: list[dict]
    learning_log: Annotated[list[dict], operator.add]
    topic_outcomes: dict[str, str]
    session_completed: bool
    stop_requested: bool
    mastery_saved: bool
    report: dict
