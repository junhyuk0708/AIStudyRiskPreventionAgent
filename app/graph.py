import threading
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.config import Settings, TOPICS
from app.nodes.workflow import WorkflowNodes
from app.repositories.student_repository import SQLiteStudentRepository
from app.services.content import ContentService, load_questions
from app.services.rag import MaterialIndex, infer_topic
from app.state import StudyState
from app.tools.bindings import create_tools
from app.tools.grading import parse_answer


def build_graph(settings, repository, index, content, checkpointer=None):
    nodes = WorkflowNodes(settings, repository, content, create_tools(repository, index, content))
    builder = StateGraph(StudyState)
    for name in ("load_student", "diagnose", "retrieve_material", "explain", "generate_quiz", "wait_for_answer",
                 "grade", "update_mastery", "analyze_wrong", "advance_topic", "generate_report"):
        builder.add_node(name, getattr(nodes, name))
    builder.add_edge(START, "load_student")
    builder.add_edge("load_student", "diagnose")
    builder.add_conditional_edges("diagnose", lambda s: "study" if s.get("current_topic") else "report",
                                  {"study": "retrieve_material", "report": "generate_report"})
    builder.add_edge("retrieve_material", "explain")
    builder.add_edge("explain", "generate_quiz")
    builder.add_conditional_edges("generate_quiz", lambda s: "wait" if s.get("current_question") else "advance",
                                  {"wait": "wait_for_answer", "advance": "advance_topic"})
    builder.add_conditional_edges("wait_for_answer", lambda s: "stop" if s.get("stop_requested") else "grade",
                                  {"stop": "generate_report", "grade": "grade"})
    builder.add_edge("grade", "update_mastery")
    builder.add_conditional_edges("update_mastery",
                                  lambda s: "wrong" if not s["last_grade"]["correct"] else nodes.mastery_router(s),
                                  {"wrong": "analyze_wrong", "retry": "retrieve_material", "advance": "advance_topic"})
    builder.add_conditional_edges("analyze_wrong", nodes.mastery_router,
                                  {"retry": "retrieve_material", "advance": "advance_topic"})
    builder.add_conditional_edges("advance_topic", lambda s: "study" if s.get("current_topic") else "report",
                                  {"study": "retrieve_material", "report": "generate_report"})
    builder.add_edge("generate_report", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


class StudyAgent:
    def __init__(self, settings, repository, index, content, checkpointer=None):
        self.settings, self.repository, self.index = settings, repository, index
        self.graph = build_graph(settings, repository, index, content, checkpointer)
        self._lock = threading.RLock()

    def config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id},
                "recursion_limit": 30 + self.settings.max_session_topics * self.settings.max_topic_attempts * 12}

    def start(self, student_id="demo", topic=None, request="내 AI 시험 대비 상태를 진단해줘") -> tuple[str, dict]:
        if topic is None:
            inferred = infer_topic(request)
            topic = inferred if inferred in TOPICS else None
        if topic is not None and topic not in TOPICS:
            raise ValueError("지원하지 않는 주제입니다.")
        session_id = uuid.uuid4().hex
        thread_id = f"{student_id}:{session_id}"
        with self._lock:
            self.graph.invoke({"student_id": student_id, "session_id": session_id, "requested_topic": topic,
                               "user_request": request, "messages": [HumanMessage(content=request)], "learning_log": []}, self.config(thread_id))
            return thread_id, self.state(thread_id)

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state(self.config(thread_id)).values)

    def answer(self, thread_id: str, question_id: str, answer: str) -> dict:
        parse_answer(answer)  # Invalid input never resumes the graph or counts as a wrong answer.
        with self._lock:
            state = self.state(thread_id)
            if state.get("session_completed") or not state.get("current_question"):
                raise ValueError("답안을 기다리는 문제가 없습니다.")
            if state["current_question"]["id"] != question_id:
                raise ValueError("이미 제출했거나 현재 문제가 아닌 답안입니다.")
            self.graph.invoke(Command(resume=answer), self.config(thread_id))
            return self.state(thread_id)

    def finish(self, thread_id: str) -> dict:
        with self._lock:
            state = self.state(thread_id)
            if not state:
                raise ValueError("학습 세션을 찾을 수 없습니다.")
            if not state.get("session_completed"):
                self.graph.invoke(Command(resume={"action": "stop"}), self.config(thread_id))
            return self.state(thread_id)


def create_agent(settings: Settings | None = None) -> StudyAgent:
    settings = settings or Settings.from_env()
    questions = load_questions(settings.data_dir / "questions")
    index = MaterialIndex(settings)
    if index.count() == 0:
        index.build([settings.data_dir / "materials", *sorted(settings.root.glob("*.pdf"))], questions)
    repo = SQLiteStudentRepository(settings.database_path, settings.data_dir / "students" / "sample_student.json")
    return StudyAgent(settings, repo, index, ContentService(settings, questions))
