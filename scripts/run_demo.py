"""Reproducible wrong → review → correct scenario, isolated from real student history."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cli import show_feedback, show_report
from app.config import PROJECT_ROOT, Settings
from app.graph import create_agent, StudyAgent
from app.repositories.student_repository import SQLiteStudentRepository
from app.services.content import ContentService, load_questions
from app.services.rag import MaterialIndex


def run_demo(output: Path, workspace_materials: bool = False, mode: str = "offline",
             max_topic_attempts: int | None = None, max_session_topics: int | None = None,
             request: str = "내 AI 시험 대비 상태를 진단해줘") -> dict:
    workspace = Settings.from_env(mode)
    settings = replace(workspace,
                       max_topic_attempts=max_topic_attempts if max_topic_attempts is not None else workspace.max_topic_attempts,
                       max_session_topics=max_session_topics if max_session_topics is not None else workspace.max_session_topics)
    root = PROJECT_ROOT / "artifacts" / "demo_sessions" / uuid.uuid4().hex
    for folder in ("materials/markdown", "questions", "students"):
        (root / "data" / folder).mkdir(parents=True, exist_ok=True)
    for path in (PROJECT_ROOT / "data" / "materials" / "markdown").glob("sample_*.md"):
        shutil.copyfile(path, root / "data" / "materials" / "markdown" / path.name)
    for relative in ("questions/seed_questions.json", "students/sample_student.json"):
        shutil.copyfile(PROJECT_ROOT / "data" / relative, root / "data" / relative)
    settings = replace(settings, root=root)
    if workspace_materials:
        index = MaterialIndex(workspace)
        if index.count() == 0:
            raise ValueError(f"먼저 scripts/build_index.py --mode {mode} 명령으로 색인을 만드세요.")
        agent = StudyAgent(settings,
                           SQLiteStudentRepository(settings.database_path, root / "data" / "students" / "sample_student.json"),
                           index, ContentService(settings, load_questions(workspace.data_dir / "questions")))
    else:
        agent = create_agent(settings)
    thread, state = agent.start("demo", request=request)
    study_steps = []
    print(f"초기 취약 주제: {state['current_topic']} · 위험도 {state['risk_score']:.2f}", flush=True)
    while not state["session_completed"]:
        q = state["current_question"]
        study_steps.append({"explanation": state["explanation"],
                            "citations": state.get("explanation_citations", []),
                            "question": q})
        wrong = state["attempt_count"] == 0
        answer_index = (q["answer_index"] + 1) % 4 if wrong else q["answer_index"]
        print(f"\n출제 {q['id']} ({q['difficulty']}) · {'의도적 오답' if wrong else '정답'} 입력", flush=True)
        state = agent.answer(thread, q["id"], str(answer_index + 1))
        show_feedback(state)
    report = state["report"]
    report["study_steps"] = study_steps
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    show_report(report)
    print("\n실행 경로:")
    print(" → ".join(e["node"] for e in report["execution_log"]))
    print(f"\n리포트 + 전체 로그: {output}")
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "demo_report.json")
    parser.add_argument("--workspace-materials", action="store_true", help="기존 워크스페이스 색인으로 검증; 학생 이력은 별도 저장")
    parser.add_argument("--mode", choices=["offline", "api"], default="offline", help="api는 실제 API 사용량이 발생합니다.")
    parser.add_argument("--max-topic-attempts", type=int, help="주제당 최대 풀이 수 (기본 4)")
    parser.add_argument("--max-session-topics", type=int, help="최대 학습 주제 수 (기본 3)")
    parser.add_argument("--request", default="내 AI 시험 대비 상태를 진단해줘", help="특정 학습 질문으로 시작")
    args = parser.parse_args()
    run_demo(args.output, args.workspace_materials, args.mode, args.max_topic_attempts, args.max_session_topics, args.request)
