import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

from app.config import Settings, TOPICS

RISK_LABELS = {"stable": "안정", "review": "복습 권장", "high_risk": "집중 복습"}
DIFFICULTY_LABELS = {"basic": "기초", "intermediate": "응용", "advanced": "심화"}
OUTCOME_LABELS = {"passed": "1차 통과", "needs_manual_review": "추가 복습", "not_studied": "이번 세션 미학습", "stopped": "학습 중 종료"}


def render_report(report):
    import pandas as pd

    st.subheader("이번 학습의 변화")
    left, middle, right = st.columns(3)
    left.metric("학습 위험도", f"{report['risk_after']:.2f}", f"{report['risk_after'] - report['risk_before']:+.2f}", delta_color="inverse")
    middle.metric("푼 문제", f"{report['attempts']}개")
    right.metric("맞힌 문제", f"{report['correct']}개")
    table = pd.DataFrame([{"주제": row["label"], "학습 전": row["before"], "학습 후": row["after"],
                           "풀이 수": row["attempts"], "결과": OUTCOME_LABELS.get(row["outcome"], row["outcome"])} for row in report["topics"]])
    st.bar_chart(table.set_index("주제")[["학습 전", "학습 후"]], horizontal=True, stack=False, color=["#CBD5E1", "#0D9488"])
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown("**다음 복습 순서**")
    st.write(" → ".join(TOPICS[t] for t in report["next_review_priorities"]) or "현재 기준으로 복습이 필요한 주제가 없습니다.")
    if report["needs_manual_review"]:
        st.info("추가 자료와 함께 다시 살펴볼 주제: " + ", ".join(TOPICS[t] for t in report["needs_manual_review"]))
    if report["error_type_distribution"]:
        st.write("이번 세션 오답 유형", report["error_type_distribution"])
    with st.expander("학습 진행 평가와 기록"):
        st.json(report["evaluation"])
        st.dataframe(pd.DataFrame(report["execution_log"])[["timestamp", "node", "tool", "topic", "status"]], hide_index=True)
    st.download_button("학습 리포트 저장", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name=f"study-report-{report['session_id'][:8]}.json", mime="application/json")


def main():
    st.set_page_config(page_title="한 문제씩 · AI 학습 코치", page_icon="📘", layout="wide")
    st.markdown("""<style>
        .stApp {background: #F7F9FC; color: #172B45;}
        [data-testid="stSidebar"] {background: #EDF2F7;}
        .block-container {max-width: 1180px; padding-top: 2.5rem;}
        h1, h2, h3 {letter-spacing: -0.04em; word-break: keep-all; overflow-wrap: break-word;}
        @media (max-width: 640px) {h1 {font-size: 2rem !important; line-height: 1.3 !important;}}
        [data-testid="stMetric"] {background: white; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px;}
        div.stButton > button[kind="primary"] {background: #0F766E; border-color: #0F766E;}
    </style>""", unsafe_allow_html=True)
    pages = ["CBT · 이해 확인", "기존 Agent 실험", "교재 검색 실험"]
    entry = 2 if st.query_params.get("view") == "retrieval" else 0
    page = st.sidebar.selectbox("학습 방식", pages, index=entry, key="study_mode_ui")
    st.caption("AI STUDY COACH")
    if page == "교재 검색 실험":
        from app.retrieval_eval_ui import render_retrieval_eval

        render_retrieval_eval()
        return
    if page == "CBT · 이해 확인":
        from app.cbt_ui import render_cbt

        st.title("문제를 넘어, 이해까지.")
        st.write("한 문제씩 풀고, 헷갈리는 기준은 내 말로 설명하며 확인해 보세요.")
        render_cbt()
        return

    from app.graph import create_agent
    from app.services.content import public_question
    from app.services.risk_engine import diagnose

    st.title("약한 개념부터, 한 문제씩.")
    st.write("현재 이해도를 확인하고, 설명과 문제 풀이로 부족한 부분을 채워보세요.")
    if "agent" not in st.session_state:
        with st.spinner("학습자료를 준비하고 있습니다."):
            try:
                st.session_state.agent = create_agent(Settings.from_env())
            except Exception as exc:
                st.error(f"학습 환경을 준비하지 못했습니다 ({type(exc).__name__}). README의 실행 설정을 확인해 주세요.")
                st.stop()
    agent = st.session_state.agent
    thread = st.session_state.get("thread")
    state = agent.state(thread) if thread else None
    active = bool(state and not state["session_completed"])
    with st.sidebar:
        st.subheader("나의 학습")
        students = sorted(set(["demo", *agent.repository.list_students()]))
        chosen = st.selectbox("학습자", students, disabled=active)
        new_student = st.text_input("새 학습자 ID (선택)", max_chars=64, disabled=active)
        student_id = new_student.strip() or chosen
        topic = st.selectbox("학습 주제", [None, *TOPICS], format_func=lambda t: "취약 주제 자동 추천" if t is None else TOPICS[t], disabled=active)
        request = st.text_input("궁금한 내용 (선택)", placeholder="Top-K와 Top-P 차이가 헷갈려요", disabled=active)
        if st.button("진단하고 학습 시작", type="primary", disabled=active, width="stretch"):
            try:
                with st.spinner("이해도를 진단하고 자료를 찾고 있습니다."):
                    new_thread, _ = agent.start(student_id, topic, request or "내 AI 시험 대비 상태를 진단해줘")
                st.session_state.thread = new_thread
                st.session_state.pop("feedback", None)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"학습을 시작하지 못했습니다 ({type(exc).__name__}).")
        st.divider()
        try:
            student = agent.repository.load(state["student_id"] if active else student_id)
            diagnosis = diagnose(student["mastery_score"], student["recent_accuracy"], student["wrong_history"])
            st.metric("학습 위험도", f"{diagnosis['risk_score']:.2f}")
            st.caption(RISK_LABELS[diagnosis["risk_level"]] + " · 0에 가까울수록 안정")
            for key, label in TOPICS.items():
                score = student["mastery_score"][key]
                st.progress(score, text=f"{label} · {score:.0%}")
        except ValueError as exc:
            st.error(str(exc))
        st.caption(f"이해도 75%부터 1차 통과 · 주제당 최대 {agent.settings.max_topic_attempts}문제")
        st.caption("로컬 데모 · 자료 발췌와 문제은행 사용" if agent.settings.mode == "offline" else "AI 설명 · 검색 근거로 문제 생성")
    feedback = st.session_state.get("feedback")
    if feedback:
        with st.container(border=True):
            (st.success if feedback["correct"] else st.info)("정답입니다!" if feedback["correct"] else "헷갈린 부분을 확인하고 다시 해봐요.")
            st.write(feedback["question"])
            st.markdown(f"**정답: {feedback['answer_index'] + 1}번** · {feedback['explanation']}")
            if feedback.get("analysis"):
                st.write(feedback["analysis"]["reason"])
                st.caption("다음 학습: " + feedback["analysis"]["recommended_action"])
    if not state:
        st.markdown("### 오늘의 학습 순서")
        columns = st.columns(3)
        for col, title, description in zip(columns, ["01 · 취약 개념 확인", "02 · 이해하고 풀기", "03 · 변화 확인"],
                                            ["오답 이력과 주제별 이해도로 우선순위를 정해요.", "자료를 읽고 문제를 풀어요. 틀리면 다른 문제로 연습해요.", "학습 전후 변화와 다음 복습 순서를 확인해요."]):
            with col, st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(description)
        st.info("왼쪽에서 학습자를 선택하고 ‘진단하고 학습 시작’을 눌러주세요.")
        return
    st.caption(f"학습자 {state['student_id']} · 이번 세션 {state['attempt_count']}문제 풀이")
    if state["session_completed"]:
        render_report(state["report"])
        return
    st.subheader(TOPICS[state["current_topic"]])
    with st.container(border=True):
        st.markdown(state["explanation"])
        if state.get("explanation_citations"):
            with st.expander("문장별 인용 근거"):
                for i, citation in enumerate(state["explanation_citations"], 1):
                    location = f"{citation['page']}쪽" if citation["page"] else "페이지 없는 문서"
                    st.caption(f"[{i}] {citation['source']} · {location}")
                    st.text(citation["quote"])
    question = public_question(state["current_question"])
    st.caption(f"{DIFFICULTY_LABELS[question['difficulty']]} · 이 주제 {state['topic_attempts'].get(state['current_topic'], 0) + 1}번째 문제")
    if question.get("requested_difficulty", question["difficulty"]) != question["difficulty"]:
        st.caption("남아 있는 문제 중 가장 가까운 난이도로 출제했습니다.")
    if not question["source_grounded"]:
        st.caption("문제은행 원문 문항 · 현재 검색 결과와의 근거 일치 미확인")
    with st.form(key=f"quiz-{question['id']}"):
        st.markdown(f"### {question['question']}")
        selected = st.radio("답안을 선택하세요", range(4), index=None, format_func=lambda i: f"{i + 1}. {question['choices'][i]}")
        submitted = st.form_submit_button("답안 제출", type="primary")
    if submitted:
        if selected is None:
            st.info("답안을 하나 선택해 주세요.")
        else:
            try:
                with st.spinner("답안을 확인하고 다음 학습을 준비합니다."):
                    next_state = agent.answer(thread, question["id"], str(selected + 1))
                analysis = next((w for w in reversed(next_state["wrong_history"]) if w["question_id"] == question["id"] and w["session_id"] == next_state["session_id"]), None)
                st.session_state.feedback = {**next_state["last_grade"], "question": question["question"], "analysis": analysis}
                st.rerun()
            except Exception as exc:
                st.error(f"답안을 처리하지 못했습니다 ({type(exc).__name__}).")
    with st.expander("설명에 사용한 자료"):
        for doc in state["retrieved_docs"]:
            location = f"{doc['page']}쪽" if doc["page"] else "페이지 없는 문서"
            st.markdown(f"**{doc['source']} · {location}**")
            if doc.get("extraction", "").startswith("windows_ocr"):
                st.caption("이미지에서 인식한 텍스트입니다. 수식과 표는 원본 페이지를 함께 확인하세요.")
            st.text(doc["text"])
    if st.button("여기까지 학습하고 리포트 보기"):
        agent.finish(thread)
        st.rerun()


if __name__ == "__main__":
    main()
