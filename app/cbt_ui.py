"""The existing Streamlit visual style with immediate CBT and opt-in understanding checks."""
import json
import time

import streamlit as st

from app.config import Settings
from app.services.cbt import create_cbt
from app.services.cbt_materials import (CHAPTER_LABELS, TYPE_LABELS, available_questions, check_prompt,
                                      filter_questions, materials_for, question_topics, question_type,
                                      select_bank, supports_understanding, topic_label, understanding_topics)
from app.services.cbt_grading import answer_text

OBSERVATIONS = {"criterion_explained": "핵심 기준을 설명했어요", "needs_clarification": "조금 더 확인해 볼게요",
                "concept_confusion": "구분할 기준을 살펴봐요", "calculation_check": "계산 과정을 확인해 봐요"}


def _feedback(service, check_id):
    with st.spinner("작성한 설명과 자료를 비교하고 있어요. 잠시 기다려 주세요."):
        service.run_check(check_id)
    st.rerun()


def _source(material):
    suffix = f" · {material['line_start']}행부터" if material.get("line_start") else ""
    st.caption(material["source"] + suffix)


def _check_panel(service, session_id, question, checks, panel_key):
    repo = service.repository
    with st.container(border=True):
        st.subheader("내 말로 이해 확인")
        suggestion = service.intervention(session_id)
        topics = understanding_topics(question)
        initial = (checks[-1].get("topic") if checks else None) or service.focus_topic(session_id)
        topic = st.selectbox("확인할 개념", topics, index=topics.index(initial), format_func=topic_label,
                             key=f"check-topic:{session_id}:{question['id']}") if len(topics) > 1 else topics[0]
        checks = [c for c in checks if (c.get("topic") or question["topic"]) == topic]
        latest = checks[-1] if checks else None
        prompt = check_prompt(question, topic)
        trigger = "repeated_errors" if suggestion and suggestion["topic"] == topic else "requested"
        st.caption(f"{topic_label(topic)} · 작성한 근거에 따라 추가 질문, 개념 자료, 다른 문제를 제안해요.")
        if latest:
            st.caption("내가 쓴 설명")
            st.text(latest["answer"])
            if latest["status"] == "ok":
                result = latest["result"]
                st.markdown(f"**{OBSERVATIONS[result['observation']]}**")
                st.write(result["feedback"])
                st.caption("다음 학습을 제안한 이유: " + result["reason"])
                st.caption(f"AI 피드백 · {result['seconds']:.1f}초")
                with st.expander("피드백의 근거 확인"):
                    st.write("학생 답변에서 확인한 문구")
                    st.text(result["student_quote"])
                    st.write("자료의 근거")
                    st.text(result["evidence_quote"])
                    _source(result["material"])
                if result["action"] == "review_material":
                    st.markdown(result["material"]["text"])
                    _source(result["material"])
                    repo.append(session_id, "material_viewed", {"check_id": latest["id"], "material_id": result["material_id"]},
                                key=f"material:{latest['id']}")
                if result["action"] == "practice_question":
                    st.markdown("**추천 문제**")
                    st.write(result["next_question"]["question"])
                    if result["next_question"].get("outside_selection"):
                        st.caption("수락하면 선택한 풀이 범위에 추천 문제 1문항이 추가돼요.")
                    if st.button("추천 문제 풀기", type="primary", key=f"practice:{latest['id']}"):
                        try:
                            service.start_practice(session_id, latest["id"])
                            st.rerun()
                        except ValueError as exc:
                            st.info(str(exc))
                if result["action"] in {"ask_followup", "review_material"}:
                    prompt = result["followup_question"]
                    trigger = "followup"
                else:
                    prompt = "풀이 기준을 더 확인하고 싶다면, 지금 이해한 내용이나 헷갈리는 점을 적어 주세요."
                    trigger = "followup"
            else:
                if latest["status"] == "error":
                    st.info(latest["error"]["message"] + " 작성한 설명은 저장되어 있어요.")
                else:
                    st.info("저장된 설명의 피드백이 아직 완료되지 않았어요. 중단된 요청은 잠시 뒤 다시 시도할 수 있어요.")
                prompt = latest["prompt"]
                if st.button("저장한 답변으로 다시 시도", key=f"retry:{latest['id']}"):
                    _feedback(service, latest["id"])

        try:
            ready = Settings.from_env().mode == "api"
        except ValueError:
            ready = False
        if not ready:
            st.info("AI 피드백 연결이 준비되지 않았어요. 아래 자료를 확인하면서 기본 문제 풀이는 계속할 수 있어요.")
            for material in materials_for(question, service.bank_for(session_id), topic):
                with st.expander(material["title"]):
                    st.markdown(material["text"])
                    _source(material)
        st.write(prompt)
        draft = latest["answer"] if latest and latest["status"] != "ok" else ""
        revision = latest["id"] if latest else "first"
        with st.form(f"explanation:{session_id}:{question['id']}:{revision}"):
            answer = st.text_area("판단 근거를 한두 문장으로 적어 주세요", value=draft, max_chars=1500,
                                  key=f"reason:{session_id}:{question['id']}:{revision}")
            submitted = st.form_submit_button("설명 보내고 피드백 받기", type="primary", disabled=not ready)
        if submitted:
            try:
                check_id = service.submit_check(session_id, answer, prompt, trigger, topic)
            except ValueError as exc:
                st.info(str(exc))
            else:
                _feedback(service, check_id)
        if len(checks) > 1:
            with st.expander("이전 설명과 피드백"):
                for check in checks[:-1]:
                    st.caption(check["created_at"])
                    st.write(check["prompt"])
                    st.text(check["answer"])
                    if check["result"]:
                        st.write(check["result"]["feedback"])
        if st.button("이해 확인 닫고 계속 풀기", key=f"close:{session_id}:{question['id']}"):
            st.session_state[panel_key] = False
            repo.append(session_id, "check_dismissed", {"question_id": question["id"]})
            st.rerun()


def _report(service, session_id):
    repo = service.repository
    attempts, checks = repo.attempts(session_id), repo.checks(session_id)
    st.subheader("이번에 확인한 것")
    left, middle, right = st.columns(3)
    left.metric("푼 문제", len(attempts))
    middle.metric("자동 채점 정답", sum(a["correct"] is True for a in attempts))
    right.metric("설명을 확인한 횟수", sum(c["status"] == "ok" for c in checks))
    if attempts:
        st.dataframe([{"주제": topic_label(a["topic"]), "문항": a["question_id"],
                       "풀이 결과": "모범답안 비교" if a["correct"] is None else "정답" if a["correct"] else "오답",
                       "전에 본 문제": "예" if a["previously_seen"] else "아니요 / 미확인"}
                      for a in attempts], hide_index=True, width="stretch")
    if any(a["correct"] is None for a in attempts):
        st.caption("서술형은 답안과 모범답안을 비교하는 문항으로, 자동 정오 판정과 정답 수에 포함하지 않아요.")
    practices = []
    by_check = {c["id"]: c for c in checks}
    for event in repo.events(session_id, "practice_selected"):
        payload = event["payload"]
        check = by_check.get(payload["check_id"], {})
        q = service.bank_for(session_id).question(payload["question_id"])
        practices.append({**payload, "topic": payload.get("topic") or check.get("topic") or q["topic"],
                          "from_question_id": payload.get("from_question_id") or check.get("question_id", "이전 문항")})
    results = {e["payload"]["check_id"]: e["payload"] for e in repo.events(session_id, "practice_result")}
    if practices:
        st.subheader("피드백 뒤 다른 문제로 확인")
        st.dataframe([{"확인한 개념": topic_label(p["topic"]), "처음 문항": p["from_question_id"],
                       "다른 문항": p["question_id"], "결과": "아직 풀지 않음" if p["check_id"] not in results else
                       "정답 선택 확인" if results[p["check_id"]]["correct"] else "오답 · 풀이 기준 재확인 필요"}
                      for p in practices], hide_index=True, width="stretch")
        st.caption("추천 문제의 풀이 결과예요. 한 번 맞혔다고 장기적인 개념 이해를 확정하지 않아요.")
    for check in checks:
        if check["result"]:
            with st.expander(OBSERVATIONS[check["result"]["observation"]] + " · " + check["question_id"]):
                st.text(check["answer"])
                st.write(check["result"]["feedback"])
                st.caption("이번에 작성한 설명을 바탕으로 한 AI 피드백입니다.")
    st.caption("방금 푼 문제와 작성한 설명을 기록했어요. 시간이 지난 뒤에도 설명할 수 있는지는 다시 확인해 보세요.")
    with st.form(f"opinion:{session_id}"):
        opinion = st.text_area("도움 된 부분이나 불편했던 점", max_chars=1500)
        if st.form_submit_button("의견 남기기") and opinion.strip():
            repo.append(session_id, "participant_feedback", {"text": opinion.strip()})
            st.success("의견을 저장했어요.")


def _study_filters(service, student):
    bank = service.bank
    st.caption(f"전체 문제은행 · {len(bank.questions)}문항")
    coverage = sum(supports_understanding(q, bank) for q in bank.questions)
    coach_only = st.checkbox("AI 이해 확인 가능한 문제만", value=coverage > 0, key="cbt_coach_only")
    st.caption(f"개념 자료가 연결된 {coverage}문항에서 AI 도움을 받을 수 있어요. 해제하면 전체 문제를 고를 수 있어요.")
    chapter = st.selectbox("단원", [None, *sorted({q.get('chapter', '기타') for q in bank.questions})],
                           format_func=lambda c: "전체 단원" if c is None else CHAPTER_LABELS.get(c, c), key="cbt_chapter")
    chapter_questions = filter_questions(bank, chapter=chapter)
    topics = sorted({t for q in chapter_questions for t in question_topics(q)})
    topic = st.selectbox("세부 토픽", [None, *topics], format_func=lambda t: "전체 토픽" if t is None else t,
                         key=f"cbt_topic:{chapter}")
    with st.expander("풀이 옵션", expanded=False):
        types = st.multiselect("문항 유형", list(TYPE_LABELS), default=list(TYPE_LABELS),
                               format_func=lambda k: TYPE_LABELS[k], key="cbt_types")
        exclude_seen = st.checkbox("이미 푼 문제 제외", value=True, key="cbt_exclude_seen")
        shuffle = st.checkbox("문제 순서 섞기", key="cbt_shuffle")
    excluded = service.repository.seen_groups(student) if exclude_seen and student.strip() else set()
    pool = filter_questions(bank, chapter=chapter, topic=topic, types=types, exclude_groups=excluded, coach_only=coach_only)
    unique_count = len({q["group"] for q in pool})
    if unique_count:
        count = st.number_input("이번에 풀 문항 수", min_value=1, max_value=unique_count,
                                value=min(20, unique_count), step=1, key=f"cbt_count:{chapter}:{topic}:{unique_count}")
        st.caption(f"조건에 맞는 {len(pool)}문항 · 같은 문제를 묶어 {unique_count}문항 풀이 가능")
    else:
        count = 1
        st.info("남은 문제가 없어요. 범위를 바꾸거나 ‘이미 푼 문제 제외’ 또는 AI 문항 필터를 해제해 주세요.")
    return {"chapter": chapter, "topic": topic, "types": types, "count": int(count),
            "shuffle": shuffle, "exclude_groups": excluded, "coach_only": coach_only}, unique_count > 0


def _answer_input(question, session_id):
    kind = question_type(question)
    key = f"answer:{session_id}:{question['id']}"
    label = lambda i: f"{i + 1}. {question['choices'][i]}"
    options = list(range(len(question["choices"])))
    if kind == "single":
        return st.radio("답안을 선택하세요", options, index=None, format_func=label, key=key)
    if kind == "multi":
        st.write("정답을 모두 선택해 주세요.")
        return [i for i in options if st.checkbox(label(i), key=f"{key}:{i}")]
    if kind == "order":
        st.write("각 보기를 한 번씩 사용해 순서를 정해 주세요.")
        return [st.selectbox(f"{position + 1}번째", options, index=None, format_func=label, key=f"{key}:{position}")
                for position in options]
    if kind == "short" and question.get("answer") in (["O"], ["X"]):
        return st.radio("O / X", ["O", "X"], index=None, key=key)
    if kind == "short":
        return st.text_input("단답을 입력해 주세요", max_chars=6000, key=key)
    st.caption("답안을 작성한 뒤 모범답안과 비교해요. 이 문항은 자동으로 채점하지 않아요.")
    return st.text_area("내 답안", max_chars=6000, height=180, key=key)


def _show_grade(question, attempt):
    selected = attempt["selected"]
    selected_indices = [selected] if type(selected) is int else selected if isinstance(selected, list) else []
    for i, choice in enumerate(question["choices"]):
        suffix = " ← 내 선택" if i in selected_indices else ""
        st.write(f"{i + 1}. {choice}{suffix}")
    if question_type(question) in {"short", "essay", "order"}:
        st.caption("내 답안")
        st.text(attempt["selected_text"])
    if attempt["correct"] is None:
        st.info("작성한 답안과 모범답안을 비교해 보세요.")
        st.markdown("**모범답안**")
    else:
        (st.success if attempt["correct"] else st.info)("정답이에요." if attempt["correct"] else "해설에서 판단 기준을 확인해 보세요.")
        st.markdown("**정답**")
    st.write(answer_text(question))
    st.write(question["explanation"])
    if question_type(question) == "short":
        st.caption("단답은 공백·대소문자를 정리한 뒤 준비된 정답 문구와 비교해요.")


def render_cbt():
    started = time.perf_counter()
    if "cbt_service" not in st.session_state or st.session_state.get("cbt_catalog_revision") != 2:
        try:
            st.session_state.cbt_service = create_cbt()
            st.session_state.cbt_catalog_revision = 2
        except (ValueError, OSError, KeyError) as exc:
            st.error("학습자료를 불러오지 못했어요. CBT HTML과 1-1 학습자료의 형식을 확인해 주세요.")
            st.caption(type(exc).__name__)
            return
    service = st.session_state.cbt_service
    repo = service.repository
    session_id = st.session_state.get("cbt_session")
    session = repo.session(session_id) if session_id else None
    active = bool(session and not session["finished_at"])
    with st.sidebar:
        st.subheader("나의 학습")
        student = st.text_input("학습자 이름", value="demo", max_chars=64, disabled=active, key="cbt_student")
        selection, can_start = ({}, False) if active else _study_filters(service, student)
        if active:
            scope = session["bank"].get("selection", {})
            st.caption(f"이번 학습 · {scope.get('topic') or CHAPTER_LABELS.get(scope.get('chapter'), '전체 범위')} · {len(session['bank']['questions'])}문항")
        if st.button("CBT 학습 시작", type="primary", disabled=active or not can_start, width="stretch"):
            try:
                st.session_state.cbt_session = repo.start(student, select_bank(service.bank, **selection))
                st.rerun()
            except ValueError as exc:
                st.info(str(exc))
        previous = repo.sessions(student) if student.strip() else []
        if previous and not active:
            choice = st.selectbox("저장된 학습", [s["id"] for s in previous],
                                  format_func=lambda sid: next(s["created_at"][:16].replace("T", " ") + " UTC · " +
                                      ("종료" if s["finished_at"] else "진행 중") for s in previous if s["id"] == sid))
            if st.button("저장된 학습 열기"):
                st.session_state.cbt_session = choice
                st.rerun()
        st.divider()
        if session:
            attempts = repo.attempts(session_id)
            st.progress(len(attempts) / len(session["bank"]["questions"]), text=f"이번 풀이 · {len(attempts)} / {len(session['bank']['questions'])}")
            if active and st.button("여기까지 학습하고 기록 보기"):
                repo.finish(session_id)
                st.rerun()
            st.download_button("학습 기록 저장", json.dumps(repo.export(session_id), ensure_ascii=False, indent=2),
                               file_name=f"cbt-study-{session_id[:8]}.json", mime="application/json")
        st.caption(service.bank.origin + f" · {len(service.bank.questions)}문항")
        st.caption("AI 코치 · 풀이 근거 확인 → 보충 → 다른 문제로 확인")

    if not session:
        mapped_count = sum(bool(question_topics(q)) for q in service.bank.questions)
        st.subheader(f"준비된 {len(service.bank.questions)}문항으로 시작하세요")
        coverage = sum(supports_understanding(q, service.bank) for q in service.bank.questions)
        st.write(f"AI 이해 확인이 연결된 {coverage}문항부터 시작해요. 단원·토픽과 풀 개수를 골라 주세요.")
        st.caption(f"세부 토픽이 연결된 {mapped_count}문항은 토픽별로, 나머지는 전체·단원별로 찾을 수 있어요.")
        cols = st.columns(3)
        for col, title, description in zip(cols, ["01 · 풀면서 확인", "02 · 내 말로 설명", "03 · 다른 문제로 확인"],
                                           ["바로 채점하고, 같은 개념의 오답이 반복되면 확인 질문을 먼저 꺼내요.", "설명을 보내면 AI가 풀이 근거를 읽고 필요한 도움을 골라요.", "피드백 뒤 다른 문제의 풀이 결과까지 이어서 기록해요."]):
            with col, st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(description)
        st.info("학습 메뉴에서 이름을 입력하고 ‘CBT 학습 시작’을 눌러주세요. 모바일에서는 왼쪽 위 ≫로 메뉴를 열 수 있어요.")
        return
    if session["finished_at"]:
        _report(service, session_id)
        return

    if session["bank"]["version"] != service.bank.version:
        st.info(f"이 학습은 이전에 선택한 {len(session['bank']['questions'])}문항 범위를 유지하고 있어요. 현재 문제은행으로 새 학습을 시작할 수 있어요.")
        if st.button("현재 기록을 저장하고 새 범위 고르기"):
            repo.finish(session_id)
            st.session_state.pop("cbt_session", None)
            st.rerun()

    question = service.current(session_id)
    supported = supports_understanding(question, service.bank_for(session_id))
    attempts = repo.attempts(session_id)
    attempt = next((a for a in attempts if a["question_id"] == question["id"]), None)
    checks = [c for c in repo.checks(session_id) if c["question_id"] == question["id"]] if attempt else []
    panel_key = f"panel:{session_id}:{question['id']}"
    suggestion = service.intervention(session_id) if attempt else None
    panel_events = [e for e in repo.events(session_id) if e["kind"] in {"check_opened", "check_dismissed"}
                    and e["payload"]["question_id"] == question["id"]]
    dismissed = bool(panel_events and panel_events[-1]["kind"] == "check_dismissed")
    opened = st.session_state.get(panel_key, not dismissed and bool(checks or panel_events))
    intervene = bool(suggestion and not checks and not dismissed)
    if intervene:
        repo.append(session_id, "intervention_suggested", {"question_id": question["id"], **suggestion},
                    key=f"suggestion:{question['id']}")
        if not opened:
            st.session_state[panel_key] = True
            opened = True
            repo.append(session_id, "check_opened", {"question_id": question["id"], "trigger": "repeated_errors",
                        "automatic": True, "topic": suggestion["topic"]}, key=f"auto-check-opened:{question['id']}")
    st.caption(f"학습자 {session['student']} · {topic_label(question['topic'])} · {TYPE_LABELS[question_type(question)]} · 문항 {question['id']}")
    st.caption("AI 이해 확인 가능 · 답안 제출 후 ‘이해 확인하기’에서 풀이 근거를 적어 주세요." if supported else
               "기본 CBT 문항 · 이 문제의 AI 개념 자료는 아직 연결되지 않았어요.")
    practice = next((e["payload"] for e in repo.events(session_id, "practice_selected") if e["payload"]["question_id"] == question["id"]), None)
    if practice:
        st.info(f"피드백 뒤 다른 문제로 확인하는 중이에요 · {topic_label(practice.get('topic') or question['topic'])}")
    repo.append(session_id, "question_shown", {"question_id": question["id"], "seconds": round(time.perf_counter() - started, 4),
                                              "api_calls": 0}, key=f"shown:{question['id']}")
    with st.container(border=True):
        st.subheader(question["question"])
        if not attempt:
            with st.form(f"cbt-quiz:{session_id}:{question['id']}"):
                selected = _answer_input(question, session_id)
                previously_seen = st.checkbox("이전에 본 문제예요", key=f"seen:{session_id}:{question['id']}")
                submitted = st.form_submit_button("답안 제출", type="primary")
            if submitted:
                try:
                    service.answer(session_id, question["id"], selected, previously_seen)
                    st.rerun()
                except ValueError as exc:
                    st.info(str(exc))
        else:
            if suggestion and opened:
                st.info("오답이에요. 반복된 풀이 기준을 아래에서 바로 확인해 볼 수 있어요.")
                with st.expander("내 답안·정답·기본 해설 보기"):
                    _show_grade(question, attempt)
            else:
                _show_grade(question, attempt)
                repo.append(session_id, "explanation_viewed", {"question_id": question["id"]}, key=f"explanation:{question['id']}")
        st.caption("문항 출처: " + question["source"])

    if not attempt:
        return
    if intervene:
        history_label = "이전 학습을 포함해 " if suggestion["includes_previous_sessions"] else ""
        st.info(f"{history_label}‘{topic_label(suggestion['topic'])}’가 연결된 서로 다른 문제에서 오답 {suggestion['wrong_count']}회를 확인했어요. "
                "잠깐, 어떤 기준으로 풀었는지 확인해 볼게요. 아래 질문에 답하거나 닫고 계속 풀 수 있어요.")
    if practice:
        st.caption("다른 문제에서 정답 선택을 확인했어요. 풀이 기준까지 점검하려면 이해 확인을 요청해 주세요." if attempt["correct"] else
                   "추천 문제에서도 오답이 나왔어요. 이해 확인을 요청하면 앞선 피드백과 이번 결과를 함께 참고해요.")
    if opened and supported:
        _check_panel(service, session_id, question, checks, panel_key)
    left, right = st.columns(2)
    with left:
        if supported and st.button("이해 확인하기", disabled=opened, width="stretch"):
            st.session_state[panel_key] = True
            repo.append(session_id, "check_opened", {"question_id": question["id"],
                        "trigger": "repeated_errors" if suggestion else "requested", "automatic": False})
            st.rerun()
        if not supported:
            st.caption("이 문항은 준비된 해설로 학습해요. AI 문항 필터를 켜면 이해 확인이 가능한 문제를 고를 수 있어요.")
    remaining = available_questions(service.bank_for(session_id), attempts)
    with right:
        if remaining:
            if st.button("다음 문제", width="stretch"):
                if opened:
                    repo.append(session_id, "check_dismissed", {"question_id": question["id"], "reason": "next_question"})
                service.next_question(session_id)
                st.rerun()
        elif st.button("학습 기록 보기", type="primary", width="stretch"):
            repo.finish(session_id)
            st.rerun()
    related_concepts = [c for c in session["bank"].get("concepts", []) if c["topic"] in question_topics(question)]
    if related_concepts:
        with st.expander("관련 개념 정리"):
            for concept in related_concepts:
                st.markdown(f"**{concept['topic']}**")
                st.write(concept["core"])
                for point in concept.get("points", []):
                    st.write("• " + point)
                if concept.get("formula"):
                    st.code(concept["formula"], language=None)
                st.write(concept.get("exam", ""))
            st.caption("출처: 기존 CBT 개념 카드")
    if not remaining:
        st.caption("선택한 범위의 문제를 모두 풀었어요. 학습 기록을 확인하고 다음 범위를 선택할 수 있어요.")
