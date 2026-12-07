from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import streamlit as st

from app.config import PROJECT_ROOT
from app.services.retrieval_eval_materials import position


STRATEGIES = {"vector": "벡터", "bm25": "BM25", "rrf": "벡터 + BM25 (RRF)", "current": "기존 재정렬"}


@st.cache_data(show_spinner=False)
def load_report(path, mtime):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def source_chunks(root, stamps):
    from app.services.retrieval_eval_materials import read_sources

    specs = {}
    for relative, expected, _, _, chapters in stamps:
        spec = {'path': relative, 'sha256': expected}
        if chapters:
            spec['theory_chapters'] = chapters
        specs[relative] = spec
    try:
        docs, _ = read_sources(Path(root), specs)
    except (ValueError, OSError):
        return {}
    chunks = {}
    for doc in docs:
        raw = json.dumps(doc.metadata, sort_keys=True, ensure_ascii=False) + doc.page_content
        chunks[hashlib.sha256(raw.encode()).hexdigest()] = doc.page_content
    return chunks


def run_form(root):
    with st.expander("새 평가 실행"):
        with st.form("run_retrieval_eval"):
            sets = {'cbt100-all': '실제 CBT 100문항 · PDF와 전 과목 학습노트',
                    'cbt100-pdf': '같은 CBT 100문항 · 기존 PDF 한 권',
                    'pilot': '기존 CBT 10문항', '100': '교재로 작성한 100문항'}
            selected_set = st.selectbox('평가셋', list(sets), format_func=sets.get)
            dataset, _, scope = selected_set.partition('-')
            mode = st.selectbox("임베딩", ["api", "offline"],
                                format_func=lambda m: "OpenAI" if m == "api" else "로컬 어휘 해시")
            query_form = st.selectbox("검색어", ["raw", "trim-cbt"],
                                      format_func=lambda q: "질문 원문" if q == "raw" else "객관식 상투어 제거")
            st.caption("OpenAI 실행은 질문을 임베딩 API로 전송합니다. 첫 실행에서는 강의 본문도 임베딩합니다.")
            submit = st.form_submit_button("평가 실행")
        if submit:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = root / "artifacts/retrieval_eval" / f"{dataset}-{mode}-{query_form}-{stamp}"
            command = [sys.executable, "-B", str(root / "scripts/run_retrieval_eval.py"),
                       "--project", str(root), "--dataset", dataset, "--mode", mode,
                       "--query-form", query_form, '--scope', scope or 'all', "--out", str(output)]
            with st.spinner("같은 질문으로 네 검색 방식을 비교하고 있습니다."):
                try:
                    completed = subprocess.run(command, cwd=root, capture_output=True, timeout=600)
                except subprocess.TimeoutExpired:
                    st.error("평가 시간이 초과됐습니다. 저장된 평가 기록은 아래에서 볼 수 있습니다.")
                    return
            if completed.returncode:
                st.error("평가를 마치지 못했습니다. 교재·OCR 판본과 선택한 임베딩 연결을 확인하세요.")
            else:
                st.session_state["retrieval_run_path"] = str(output / "results.json")
                st.success("평가를 완료했습니다.")


def configuration(report):
    dataset = "CBT" if report["dataset"].startswith("cbt-") else "교재 작성"
    model = "OpenAI" if report["mode"] == "api" else "로컬 해시"
    form = "원문" if report["query_form"] == "raw" else "상투어 제거"
    scope = ''
    if report['dataset'] == 'cbt-course-100-v1':
        scope = ' · PDF 한 권' if report['scope'] == 'pdf' else ' · PDF와 학습노트'
    return f"{dataset} {report['n']}문항 · {model} · {form}{scope}"


def outcome(case, arm):
    return case["arms"][arm]["evidence_rank"] is not None


def render_comparison(report):
    all_cases = report['cases']
    cases = [c for c in all_cases if c['gold']]
    unjudged = [c for c in all_cases if not c['gold']]
    if 'labeled_n' in report:
        st.write(f"**자료 커버리지 {len(cases)}/{len(all_cases)}문항** · 검색 전에 정답 근거를 등록한 문항입니다. "
                 f"아래 적중 수의 분모는 {len(cases)}입니다. 미판정 {len(unjudged)}문항도 같은 방식으로 검색했습니다.")
    candidates = [c["candidate_evidence_rank"] for c in cases]
    in_either_pool = sum(any(r.values()) for r in candidates)
    table = []
    for arm, label in STRATEGIES.items():
        if arm == "rrf":
            covered = in_either_pool
        else:
            component = "vector" if arm == "current" else arm
            covered = sum(r[component] is not None for r in candidates)
        stats = report["summary"][arm]
        table.append({"검색 방식": label, "후보에 근거 포함": covered, "Top-5 자료 위치 일치": stats["page_hits"],
                      "Top-5 근거 문구 일치": stats["evidence_hits"]})
    st.table(table)
    baseline = st.radio('RRF와 비교할 방식', ['bm25', 'vector'], format_func=STRATEGIES.get, horizontal=True,
                        index=0 if report['dataset']=='cbt-course-100-v1' else 1, key='baseline-'+report['dataset'])
    gained = [c for c in cases if outcome(c, 'rrf') and not outcome(c, baseline)]
    lost = [c for c in cases if not outcome(c, 'rrf') and outcome(c, baseline)]
    both = [c for c in cases if outcome(c, baseline) and outcome(c, 'rrf')]
    missed = [c for c in cases if not outcome(c, baseline) and not outcome(c, 'rrf')]
    st.write(f"{STRATEGIES[baseline]} 단독과 비교해 RRF가 근거를 새로 올린 문항은 **{len(gained)}개**, "
             f"상위 5개에서 빠뜨린 문항은 **{len(lost)}개**입니다.")
    st.caption(f"둘 다 적중 {len(both)}문항 · 둘 다 놓침 {len(missed)}문항")
    depth = report["candidate_depth_per_arm"]
    indexed = sum(c["gold_text_in_index"] for c in cases)
    st.caption(f"각 검색기의 상위 {depth}개가 후보입니다. RRF는 두 목록의 합집합을 사용합니다. "
               f"기존 재정렬은 벡터 후보 안에서 어휘 일치 순위를 반영합니다. "
               f"색인에서 등록 문구를 대조할 수 있는 문항은 {indexed}/{len(cases)}개입니다.")
    rrf_hits = report["summary"]["rrf"]["evidence_hits"]
    if rrf_hits < len(cases):
        with st.expander(f"RRF가 놓친 {len(cases) - rrf_hits}문항은 어디서 빠졌을까?"):
            st.write(f"등록 근거 문구가 색인 본문에 없는 문항은 **{len(cases) - indexed}개**입니다. "
                     f"색인에는 있지만 두 검색기의 후보에 모두 들지 못한 문항은 **{indexed - in_either_pool}개**입니다. "
                     f"근거가 후보에 들어왔으나 최종 5개에서 빠진 문항은 **{in_either_pool - rrf_hits}개**입니다.")
    filters = {"전체": all_cases}
    filters.update({label: rows for label, rows in
                    [('RRF만 적중', gained), (STRATEGIES[baseline]+'만 적중', lost), ('둘 다 적중', both),
                     ('둘 다 놓침', missed), ('근거 미판정', unjudged)] if rows})
    return filters


def render_case(root, report, case):
    st.markdown("**검색에 사용한 질문**")
    st.write(case.get("query", case["question"]))
    if case.get("query", case["question"]) != case["question"]:
        st.caption(f"원문  {case['question']}")
    st.markdown("**미리 등록한 정답 근거**")
    if not case['gold']:
        st.info(case.get('unjudged_reason', '등록한 근거 없음') + ' · 검색 적중률 분모에서 제외')
    for item in case["gold"]:
        places = ', '.join(position(item['source'], p) for p in item['pages'])
        if 'original_lines' in item:
            start, end = item['original_lines']
            places += f' (인용 {start}~{end}행)'
        st.write(f"{item['source']} · {places}  ·  {item['quote']}")
    key = report["dataset"] + report["query_form"] + case["id"]
    ranks = case["candidate_evidence_rank"]
    def ranking_label(rank):
        return f"{rank}위" if rank else "후보 밖"
    st.caption(f"중복 제거 전 첫 근거 순위  ·  벡터 {ranking_label(ranks['vector'])}  ·  "
               f"BM25 {ranking_label(ranks['bm25'])}")
    comparison = []
    for arm, label in STRATEGIES.items():
        result = case["arms"][arm]
        places = []
        for d in result['top5']:
            source = d['source']
            prefix = source.split('_', 1)[0]+' ' if source.endswith('.md') else ''
            if '모델-2_' in source:
                prefix = '3-1(2) '
            places.append(prefix + position(source, d['page']) + (' ✓' if d['gold_evidence'] else ''))
        rank = result['evidence_rank']
        comparison.append({'검색 방식':label, '상위 5개 자료 위치 (근거 문구 ✓)':'  /  '.join(places),
                           '첫 근거': f'{rank}위' if rank else ('5위 밖' if case['gold'] else '미판정')})
    st.table(comparison)
    if st.checkbox("검색된 청크 원문 보기", key="chunks-" + key):
        stamps = []
        for spec in report["corpus"].values():
            path = (root / spec["path"]).resolve()
            if not path.is_relative_to(root) or path.suffix.lower() not in {'.pdf','.md'} or not path.is_file():
                st.info("이 기록의 원본 자료를 프로젝트에 넣으면 청크 원문을 확인할 수 있습니다.")
                return
            ocr = path.with_suffix(".ocr.json")
            stamps.append((spec['path'], spec["sha256"], path.stat().st_mtime_ns,
                           ocr.stat().st_mtime_ns if ocr.exists() else 0, tuple(spec.get('theory_chapters',[]))))
        chunks = source_chunks(str(root), tuple(stamps))
        arm = st.selectbox("원문을 볼 방식", list(STRATEGIES), index=2, format_func=STRATEGIES.get, key="arm-" + key)
        for rank, item in enumerate(case["arms"][arm]["top5"], 1):
            with st.expander(f"{rank}위 · {item['source']} · {position(item['source'],item['page'])}", expanded=(rank == 1)):
                st.text(chunks.get(item["chunk_id"], "현재 원본·OCR 판본과 저장된 청크 식별자를 대조할 수 없습니다."))


def render_retrieval_eval(root=PROJECT_ROOT):
    root = Path(root).resolve()
    st.title("교재 검색 실험")
    st.write("학생이 틀린 문제에서 복습할 구절을 찾습니다. 벡터 검색은 뜻이 가까운 표현을, "
             "BM25는 교재에 쓰인 용어를 찾습니다. RRF가 두 목록의 순위를 합쳤을 때 실제 근거가 상위 5개에 들어오는지 비교합니다.")
    run_form(root)
    directory = root / "artifacts/retrieval_eval"
    paths = sorted(directory.glob("*/results.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    if not paths:
        st.info("위에서 평가를 실행하면 문항별 검색 결과가 표시됩니다.")
        return
    reports = {str(path): load_report(str(path), path.stat().st_mtime_ns) for path in paths}
    preferred = next((s for s, r in reports.items() if r["n"] == 10 and r["mode"] == "api"
                      and r["query_form"] == "raw"), str(paths[0]))
    preferred = next((s for s,r in reports.items() if r['dataset']=='cbt-course-100-v1' and r['scope']=='all'
                      and r['mode']=='api' and r['query_form']=='raw'), preferred)
    selected = st.selectbox("저장된 평가", list(reports), index=list(reports).index(preferred),
                            format_func=lambda s: f"{configuration(reports[s])}  |  {Path(s).parent.name}",
                            key="retrieval_run_path")
    report = reports[selected]
    st.caption(f"{report.get('question_origin', '기존 CBT 문항')} · 강의 {report['chunks']}청크 · "
               f"임베딩 {report['embedding'].split(':')[0]} · 질문당 상위 5개")
    filters = render_comparison(report)
    st.subheader("문항별 근거")
    default_group = list(filters).index('RRF만 적중') if 'RRF만 적중' in filters else 0
    group = st.radio("볼 문항", list(filters), index=default_group, horizontal=True, key="group-" + selected)
    cases = {c["id"]: c for c in filters[group]}
    selected_case = st.selectbox("문항", list(cases), format_func=lambda i: f"{i}  ·  {cases[i]['question'][:78]}",
                                 key="question-" + selected + group)
    render_case(root, report, cases[selected_case])
    review = Path(selected).with_name("review.csv")
    if review.is_file():
        st.download_button("원문 대조용 검토표 내려받기", review.read_bytes(), file_name="retrieval-review.csv",
                           mime="text/csv")
    st.caption("Top-5 근거 적중은 파일·PDF 쪽 또는 노트 절 위치와 등록 문구의 자동 대조 결과입니다. 최종 답변의 인용 타당성은 검토표에서 별도로 판정합니다.")
