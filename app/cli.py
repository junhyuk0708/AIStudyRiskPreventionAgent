import argparse
import json
from pathlib import Path
import sys

from app.config import Settings, TOPICS
from app.graph import create_agent
from app.services.content import public_question


def show_question(state):
    question = public_question(state["current_question"])
    print(f"\n[{TOPICS[state['current_topic']]} · {question['difficulty']}]")
    print(state["explanation"])
    print(f"\n문제: {question['question']}")
    for index, choice in enumerate(question["choices"], 1):
        print(f"  {index}. {choice}")
    if not question["source_grounded"]:
        print("문제은행 원문 기반 문항입니다. 현재 검색 결과와의 근거 일치는 확인되지 않았습니다.")


def show_feedback(state):
    grade = state.get("last_grade")
    if grade:
        print(f"\n{'정답' if grade['correct'] else '오답'} · 정답 {grade['answer_index'] + 1}번")
        print(grade["explanation"])
        print(f"Mastery: {state['mastery_score'][grade['topic']]:.2f}")
        wrong = next((w for w in reversed(state["wrong_history"]) if w["question_id"] == grade["question_id"] and w["session_id"] == state["session_id"]), None)
        if wrong:
            print(f"오답 분석 ({wrong['error_type']}): {wrong['reason']}")
            print(f"다음 행동: {wrong['recommended_action']}")


def show_report(report):
    print(f"\n학습 리포트 · {report['student_id']}")
    print(f"Risk {report['risk_before']:.2f} → {report['risk_after']:.2f} ({report['risk_level']})")
    print(f"풀이 {report['attempts']} · 정답 {report['correct']} · 오답 {report['wrong']}")
    for row in report["topics"]:
        print(f"  {row['label']}: {row['before']:.2f} → {row['after']:.2f} / {row['outcome']}")
    print("다음 복습: " + (" → ".join(TOPICS[t] for t in report["next_review_priorities"]) or "현재 취약 주제 없음"))
    print(json.dumps(report["evaluation"], ensure_ascii=False, indent=2))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AI 학습 리스크 진단 및 보충 학습")
    parser.add_argument("--student", default="demo")
    parser.add_argument("--topic", choices=list(TOPICS))
    parser.add_argument("--request", default="내 AI 시험 대비 상태를 진단해줘")
    parser.add_argument("--mode", choices=["offline", "api"])
    parser.add_argument("--output", type=Path, help="리포트와 실행 로그를 JSON 파일로 저장")
    args = parser.parse_args()
    try:
        agent = create_agent(Settings.from_env(args.mode))
        thread, state = agent.start(args.student, args.topic, args.request)
        print(f"학습 시작 · 위험도 {state['risk_score']:.2f} · 종료하려면 q")
        while not state["session_completed"]:
            show_question(state)
            try:
                answer = input("\n답안 (1~4 / A~D / q): ").strip()
            except (EOFError, KeyboardInterrupt):
                answer = "q"
            if answer.lower() == "q":
                state = agent.finish(thread)
                break
            try:
                state = agent.answer(thread, state["current_question"]["id"], answer)
                show_feedback(state)
            except ValueError as exc:
                print(str(exc))
        show_report(state["report"])
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(state["report"], ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        # API failures can include authorization headers or request bodies; do not print them.
        print(f"실행하지 못했습니다 ({type(exc).__name__}). 설정, 데이터 경로와 실행 환경을 확인하세요.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
