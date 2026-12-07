import json
from types import SimpleNamespace

import pytest

from app.config import PROJECT_ROOT
from scripts.run_retrieval_eval import BM25, DATASETS, evaluate, fuse, retrieval_query

# Gold sets quote the licensed course textbook, so they stay local and are not published.
needs_gold = pytest.mark.skipif(
    not all((PROJECT_ROOT / "data/retrieval_eval" / name).exists() for name in DATASETS.values()),
    reason="retrieval gold sets are local-only (they quote licensed course material)")


@needs_gold
def test_real_cbt_sample_is_balanced_and_preserves_unjudged_cases():
    from collections import Counter
    from pathlib import Path
    from scripts.run_retrieval_eval import prepare_cases

    folder = PROJECT_ROOT / 'data/retrieval_eval'
    dataset = json.loads((folder / DATASETS['cbt100']).read_text(encoding='utf-8'))
    pilot = json.loads((folder / DATASETS['pilot']).read_text(encoding='utf-8'))
    rows = dataset['cases']
    assert len({q['cbt_id'] for q in rows}) == len(rows) == 100
    counts = Counter(q['chapter'] for q in rows)
    assert len(counts) == 10 and set(counts.values()) == {10}
    assert {q['cbt_id'] for q in rows}.isdisjoint(q['cbt_id'] for q in pilot['cases'])
    assert all(q['gold'] or q['unjudged_reason'] for q in rows)
    fixture = {'corpus': {'pdf': {}, 'notes': {}}, 'cases': [
        {'id':'A', 'query':'A?', 'gold':[{'doc':'notes','pages':[12],'quote':'definition'}]},
        {'id':'B', 'query':'B?', 'gold':[], 'unjudged_reason':'conflicting key'}]}
    assert [g for _, _, g in prepare_cases(fixture, PROJECT_ROOT, {'pdf':Path('lecture.pdf')})] == [[], []]


def test_notes_exclude_exercises_and_preserve_section_line_numbers(tmp_path):
    from app.services.retrieval_eval_materials import markdown_sections

    src = tmp_path / 'study.md'
    src.write_text('# 1. 개념\n## 설계\n근거 문장\n### 확인 문제\n정답 내용\n### 추가 개념\n추가 근거\n# 2. 범위 밖\n다른 단원\n', encoding='utf-8')
    (start, text), = markdown_sections(src, (1, 1))
    assert start == 2 and '근거 문장' in text and '추가 근거' in text
    assert '정답 내용' not in text and '다른 단원' not in text


def test_independent_keyword_candidates_enter_fusion():
    bm25 = BM25({"a": {"text": "dense"}, "b": {"text": "rare exact term"}}, str.split)
    assert bm25.search("rare", 40) == ["b"]
    assert set(fuse(["a"], ["b"])) == {"a", "b"}
    assert fuse(["a", "common"], ["b", "common"])[0] == "common"
    assert retrieval_query("A에 대한 설명으로 가장 적절한 것은?", "trim-cbt") == "A"
    assert retrieval_query("A에 대한 설명으로 적절하지 않은 것은?", "trim-cbt").endswith("적절하지 않은 것은?")


def test_page_hit_without_quote_stays_in_denominator():
    doc = {"source": "lecture.pdf", "page": 2, "text": "diagram legend"}
    class Index:
        store = SimpleNamespace(candidates=["a"], window=40)

        def search(self, query, k):
            return [doc]

    cases = [("q", "diagram", [{"source": "lecture.pdf", "pages": [2], "quote": "definition"}])]
    row, = evaluate(Index(), {"a": doc}, cases, str.split, "raw")
    assert not row["gold_text_in_index"]
    assert all(arm["page_rank"] == 1 and arm["evidence_rank"] is None for arm in row["arms"].values())


@needs_gold
def test_registered_sets_have_explicit_evidence_and_disjoint_ids():
    folder = PROJECT_ROOT / "data/retrieval_eval"
    pilot, benchmark = [json.loads((folder / DATASETS[key]).read_text(encoding="utf-8")) for key in ("pilot", "100")]
    assert len(pilot["cases"]) == 10
    rows = benchmark["cases"]
    assert len(rows) == len({row["id"] for row in rows}) == len({row["query"] for row in rows}) == 100
    assert {row["id"] for row in rows}.isdisjoint(row["id"] for row in pilot["cases"])
    assert len({row["section"] for row in rows}) == 6
    for row in rows:
        assert row["gold"]
        for label in row["gold"]:
            assert label["doc"] in benchmark["corpus"] and label["quote"].strip()
            assert label["pages"] and all(1 <= p <= 180 for p in label["pages"])
