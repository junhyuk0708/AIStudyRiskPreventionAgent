"""Compare four retrieval strategies on the same PDF chunks and question stems."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata


TOP_K = 5
RRF_K = 60
BM25_K1 = 1.2
BM25_B = 0.75
ARMS = ("vector", "current", "bm25", "rrf")
DATASETS = {"pilot": "pilot_gold.json", "100": "text_model_100.json", "cbt100": "real_cbt_100.json"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def evidence_key(doc):
    return (doc["source"], doc["page"], doc["text"])


def prepare_cases(dataset, project, sources):
    from app.services.cbt_materials import load_catalog

    cases = dataset["cases"]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("평가 문항을 한 개 이상 넣고 각 id를 고유하게 지정하세요.")
    bank = {}
    if any("cbt_id" in row for row in cases):
        files = list((project / "ChatGPT_result").glob("*원본684*.html"))
        if len(files) != 1 or digest(files[0].read_bytes()) != dataset["query_bank_sha256"]:
            raise ValueError("평가셋과 같은 판본의 CBT 원본이 필요합니다.")
        bank = {q["id"]: q["question"] for q in load_catalog(project).questions}
    prepared = []
    for row in cases:
        if ("cbt_id" in row) == ("query" in row):
            raise ValueError(f"{row['id']}에는 cbt_id 또는 query 중 하나를 지정하세요.")
        query = bank[str(row["cbt_id"])] if "cbt_id" in row else row["query"]
        gold = []
        for item in row["gold"]:
            if item['doc'] not in dataset['corpus']:
                raise ValueError(f"{row['id']}의 근거 파일을 찾을 수 없습니다.")
            if item['doc'] not in sources:
                continue
            source = sources[item["doc"]].name
            if not item["quote"].strip() or not item["pages"] or any(type(p) is not int or p < 1 for p in item["pages"]):
                raise ValueError(f"{row['id']}의 근거 문구와 1부터 시작하는 PDF 쪽수를 확인하세요.")
            label = {"source": source, "pages": item["pages"], "quote": item["quote"]}
            if 'original_lines' in item:
                label['original_lines'] = item['original_lines']
            gold.append(label)
        if not query.strip() or (not row['gold'] and not row.get('unjudged_reason')):
            raise ValueError(f"{row['id']}의 질문 또는 정답 근거가 비었습니다.")
        prepared.append((row["id"], query, gold))
    if len({normalized(query) for _, query, _ in prepared}) != len(prepared):
        raise ValueError("동일한 질문이 두 번 들어 있습니다.")
    return prepared


class ScopedStore:
    """Keep the service's vector candidates for the other arms, using one query embedding."""

    def __init__(self, store, scope, ids):
        self.store = store
        self.scope = scope
        self.ids = ids
        self.candidates = []
        self.window = 0

    def get(self, *, include):
        # MaterialIndex.count() requests only IDs.
        return {"ids": self.ids}

    def similarity_search(self, query, k, filter=None):
        where = {"$and": [self.scope, filter]} if filter else self.scope
        candidates = self.store.similarity_search(query, k=min(k, len(self.ids)), filter=where)
        self.candidates = [d.id for d in candidates]
        self.window = k
        return candidates


class BM25:
    def __init__(self, documents, tokenize):
        self.tokenize = tokenize
        self.postings = defaultdict(list)
        self.lengths = {}
        for key, doc in documents.items():
            tokens = tokenize(doc["text"])
            self.lengths[key] = len(tokens)
            for token, frequency in Counter(tokens).items():
                self.postings[token].append((key, frequency))
        self.size = len(documents)
        self.average = sum(self.lengths.values()) / self.size
        if not self.average:
            raise ValueError("토큰을 추출할 수 있는 강의 청크가 없습니다.")

    def search(self, query, limit):
        scores = defaultdict(float)
        for token in sorted(set(self.tokenize(query))):
            postings = self.postings.get(token, ())
            idf = math.log1p((self.size - len(postings) + 0.5) / (len(postings) + 0.5))
            for key, tf in postings:
                norm = 1 - BM25_B + BM25_B * self.lengths[key] / self.average
                scores[key] += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * norm)
        return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def distinct_top(ranking, texts):
    # Same text normalization and similarity threshold as MaterialIndex.search.
    kept = []
    for key in ranking:
        if any(SequenceMatcher(None, texts[key], texts[old]).ratio() >= 0.90 for old in kept):
            continue
        kept.append(key)
        if len(kept) == TOP_K:
            break
    return kept


def first_rank(ranking, eligible):
    return next((i for i, key in enumerate(ranking, 1) if key in eligible), None)


def retrieval_query(question, query_form):
    if query_form == "raw":
        return question
    # Strip one positive multiple-choice suffix. Keep negations, numbers and other instructions.
    shortened = re.sub(r"에\s*대한\s*설명으로\s*(?:가장\s*)?적절한\s*것은\s*[?？.]?\s*$", "", question).strip()
    return shortened or question


def evaluate(index, corpus, cases, tokenize, query_form):
    lexical = BM25(corpus, tokenize)
    duplicate_texts = {key: re.sub(r"\W+", "", doc["text"].casefold()) for key, doc in corpus.items()}
    normalized_texts = {key: normalized(doc["text"]) for key, doc in corpus.items()}
    key_by_doc = {evidence_key(doc): key for key, doc in corpus.items()}
    rows = []
    for qid, question, gold in cases:
        # All arms see the same form of the question. The answer labels are used below.
        query = retrieval_query(question, query_form)
        current = [key_by_doc[evidence_key(doc)] for doc in index.search(query, k=TOP_K)]
        vector = index.store.candidates
        keyword = lexical.search(query, index.store.window)
        combined = fuse(vector, keyword)
        results = {
            "vector": distinct_top(vector, duplicate_texts),
            "current": current,
            "bm25": distinct_top(keyword, duplicate_texts),
            "rrf": distinct_top(combined, duplicate_texts),
        }
        pages, matches = set(), set()
        for label in gold:
            quote = normalized(label["quote"])
            for key, doc in corpus.items():
                if doc["source"] == label["source"] and doc["page"] in label["pages"]:
                    pages.add(key)
                    if quote in normalized_texts[key]:
                        matches.add(key)
        arms = {}
        for arm, ids in results.items():
            arms[arm] = {
                "page_rank": first_rank(ids, pages),
                "evidence_rank": first_rank(ids, matches),
                "top5": [{"source": corpus[key]["source"], "page": corpus[key]["page"],
                          "chunk_id": key, "gold_evidence": key in matches} for key in ids],
            }
        rows.append({
            "id": qid, "question": question, "query": query, "gold": gold,
            "gold_text_in_index": bool(matches),
            "candidate_evidence_rank": {"vector": first_rank(vector, matches), "bm25": first_rank(keyword, matches)},
            "arms": arms,
        })
    return rows


def evaluation_index(project, mode, identity, documents, embeddings, reuse_pdf=False):
    """Publish a complete Chroma snapshot keyed by provider, model and exact lecture chunks."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from langchain_chroma import Chroma

    # Use the same chunk IDs as MaterialIndex.build, including source metadata.
    keyed = {}
    for doc in documents:
        if doc.metadata["source_kind"] == "lecture":
            raw = json.dumps(doc.metadata, sort_keys=True, ensure_ascii=False) + doc.page_content
            keyed[digest(raw.encode("utf-8"))] = doc
    cache = project / "data/chroma/retrieval-eval" / f"{mode}-{digest(identity.encode())[:12]}"
    destination = cache / digest("\n".join(sorted(keyed)).encode())
    if (destination / "chroma.sqlite3").is_file():
        return destination
    cached_pdf = {}
    if reuse_pdf:
        pdf_ids = sorted(key for key, d in keyed.items() if d.metadata['source'].lower().endswith('.pdf'))
        pdf_index = cache / digest('\n'.join(pdf_ids).encode())
        if not (pdf_index/'chroma.sqlite3').is_file():
            raise ValueError('기존 PDF 임베딩 색인이 필요합니다. 이 모드에서는 PDF 본문을 전송하지 않습니다.')
        with tempfile.TemporaryDirectory(prefix='study-cached-pdf-') as tmp:
            snapshot = Path(tmp)/'snapshot'
            shutil.copytree(pdf_index, snapshot)
            with chromadb.PersistentClient(path=str(snapshot), settings=ChromaSettings(anonymized_telemetry=False)) as old:
                previous = old.get_collection('study_materials').get(ids=pdf_ids, include=['embeddings'])
                cached_pdf = dict(zip(previous['ids'], previous['embeddings'], strict=True))
        if set(cached_pdf) != set(pdf_ids):
            raise ValueError('기존 PDF 색인에 일부 벡터가 없습니다.')
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".build-") as temp:
        staging = Path(temp) / "complete"
        with chromadb.PersistentClient(path=str(staging), settings=ChromaSettings(anonymized_telemetry=False)) as client:
            store = Chroma(client=client, collection_name="study_materials", embedding_function=embeddings)
            if cached_pdf:
                collection = client.get_collection('study_materials')
                pdf_keys = list(cached_pdf)
                for start in range(0, len(pdf_keys), 48):
                    batch = pdf_keys[start:start+48]
                    collection.add(ids=batch, embeddings=[cached_pdf[k].tolist() for k in batch],
                                   documents=[keyed[k].page_content for k in batch], metadatas=[keyed[k].metadata for k in batch])
            ids = [key for key in keyed if key not in cached_pdf]
            for start in range(0, len(ids), 48):
                batch = ids[start:start + 48]
                store.add_documents([keyed[key] for key in batch], ids=batch)
            if set(store.get(include=[])["ids"]) != set(keyed):
                raise RuntimeError("강의 청크 색인이 완성되지 않았습니다.")
        # Windows can retain a native Chroma directory handle after the client exits.
        # Publish a closed copy so readers only see a complete snapshot.
        publication = Path(temp) / 'publish'
        shutil.copytree(staging, publication)
        try:
            publication.rename(destination)
        except OSError:
            if not (destination / "chroma.sqlite3").is_file():
                raise
    return destination


def query_embeddings(model, queries):
    """Embed each distinct question once. Every strategy sees the same vector."""
    from langchain_core.embeddings import Embeddings

    unique = list(dict.fromkeys(queries))
    by_text = dict(zip(unique, model.embed_documents(unique), strict=True))

    class FixedQueries(Embeddings):
        def embed_query(self, text):
            return by_text[text]

        def embed_documents(self, texts):
            return [by_text[text] for text in texts]

    return FixedQueries()


def run(args):
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from langchain_chroma import Chroma
    from app.config import Settings
    from app.services.api_connection import embedding_client
    from app.services.rag import LocalHashEmbeddings, MaterialIndex, terms
    from app.services.retrieval_eval_materials import read_sources

    class ScopedIndex(MaterialIndex):
        def __init__(self, store, mode):
            self.store = store
            self.mode = mode

    project = args.project.resolve()
    raw = args.gold.read_bytes()
    dataset = json.loads(raw.decode("utf-8-sig"))
    if args.dataset in {"100", "cbt100"} and len(dataset["cases"]) != 100:
        raise ValueError("100문항 평가에는 서로 다른 100문항이 필요합니다.")
    specs = {name: spec for name, spec in dataset['corpus'].items()
             if args.scope == 'all' or Path(spec['path']).suffix.lower() == '.pdf'}
    sources = {name: (project / spec["path"]).resolve() for name, spec in specs.items()}
    if not sources or len({p.name for p in sources.values()}) != len(sources):
        raise ValueError("교재 파일명을 고유하게 지정하세요.")
    cases = prepare_cases(dataset, project, sources)
    chunks, warnings = read_sources(project, specs)
    eligible = Counter((d.metadata["source"], d.metadata["page"], d.page_content)
                       for d in chunks if d.metadata["source_kind"] == "lecture")
    if not eligible:
        raise ValueError("PDF에서 검색 가능한 강의 본문을 찾지 못했습니다. OCR 캐시를 확인하세요.")
    settings = Settings(root=project) if args.mode == "offline" else Settings.from_env("api", root=project)
    identity = "local-hash-512-v1" if args.mode == "offline" else f"{settings.embedding_model}:{settings.base_url or 'openai'}"
    scope = {"$and": [{"source_kind": "lecture"}, {"source": {"$in": [p.name for p in sources.values()]}}]}
    embeddings = LocalHashEmbeddings() if args.mode == "offline" else embedding_client(settings)
    source_index = evaluation_index(project, args.mode, identity, chunks, embeddings, reuse_pdf=args.reuse_cached_pdf)
    # Opening a persistent Chroma collection can migrate or compact it. Use a disposable copy.
    with tempfile.TemporaryDirectory(prefix="study-retrieval-") as temp:
        snapshot = Path(temp) / "index"
        shutil.copytree(source_index, snapshot)
        with chromadb.PersistentClient(path=str(snapshot), settings=ChromaSettings(anonymized_telemetry=False)) as client:
            queries = [retrieval_query(q, args.query_form) for _, q, _ in cases]
            lookup = query_embeddings(embeddings, queries)
            store = Chroma(client=client, collection_name="study_materials", embedding_function=lookup,
                           create_collection_if_not_exists=False)
            data = store.get(where=scope, include=["documents", "metadatas"])
            corpus = {key: {"source": meta["source"], "page": meta["page"], "text": text}
                      for key, meta, text in zip(data["ids"], data["metadatas"], data["documents"], strict=True)}
            if Counter(evidence_key(d) for d in corpus.values()) != Counter(eligible.keys()):
                raise ValueError("현재 OCR·청크와 저장된 색인이 다릅니다. 같은 판본으로 색인을 구축하세요.")
            scoped = ScopedStore(store, scope, list(corpus))
            rows = evaluate(ScopedIndex(scoped, args.mode), corpus, cases, terms, args.query_form)
    for row, label in zip(rows, dataset['cases'], strict=True):
        if 'chapter' in label:
            row['chapter'] = label['chapter']
        if not row['gold']:
            row['reference_status'] = label.get('reference_status', 'outside_scope')
            row['unjudged_reason'] = label.get('unjudged_reason', '이 자료 범위에서 사전 등록한 근거 없음')
    judged = [row for row in rows if row['gold']]
    pairs = Counter((r['arms']['bm25']['evidence_rank'] is not None, r['arms']['rrf']['evidence_rank'] is not None) for r in judged)
    summary = {arm: {key: sum(row["arms"][arm][field] is not None for row in rows)
                     for key, field in (("page_hits", "page_rank"), ("evidence_hits", "evidence_rank"))}
               for arm in ARMS}
    revision = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False).stdout.strip()
    return {
        "dataset": dataset["name"], "split": dataset["split"], "gold_sha256": digest(raw),
        "question_origin": dataset.get("question_origin", "기존 CBT 문항"),
        "evaluator_sha256": digest(Path(__file__).read_bytes()),
        "repo_commit": revision, "corpus": specs, "scope": args.scope,
        "source_loader_sha256": digest((project/'app/services/retrieval_eval_materials.py').read_bytes()),
        "query_bank_sha256": dataset.get('query_bank_sha256'), "sampling": dataset.get('sampling'),
        "labeled_n": len(judged), "unjudged_n": len(rows)-len(judged),
        "bm25_vs_rrf": {"both":pairs[True,True], "bm25_only":pairs[True,False],
                        "rrf_only":pairs[False,True], "neither":pairs[False,False]},
        "chunks": len(corpus), "indexed_ids_sha256": digest("\n".join(sorted(corpus)).encode()),
        "mode": args.mode, "embedding": identity, "query_form": args.query_form, "chromadb": version("chromadb"),
        "retriever_code_sha256": digest((project / "app/services/rag.py").read_bytes()),
        "n": len(rows), "top_k": TOP_K, "candidate_depth_per_arm": scoped.window,
        "rrf_k": RRF_K, "bm25_k1": BM25_K1, "bm25_b": BM25_B,
        "topic_filter": None, "source_kind": "lecture", "extraction_warnings": warnings,
        "summary": summary, "cases": rows,
    }


def write_results(report, directory):
    directory.mkdir()
    report_path = directory / "results.json"
    review_path = directory / "review.csv"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with review_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "strategy", "page_rank", "evidence_rank", "top5_pages",
                         "cited_file", "cited_page", "cited_quote", "verdict", "failure_type", "notes"])
        for row in report["cases"]:
            for arm, outcome in row["arms"].items():
                writer.writerow([row["id"], arm, outcome["page_rank"], outcome["evidence_rank"],
                                 " | ".join(f"{d['source']} {'절 시작행' if d['source'].endswith('.md') else 'p.'}{d['page']}" for d in outcome["top5"]),
                                 "", "", "", "", "", ""])


def score_reviews(directory):
    report = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    outcomes = {(case["id"], arm): result for case in report["cases"]
                for arm, result in case["arms"].items()}
    with (directory / "review.csv").open(encoding="utf-8-sig", newline="") as file:
        entries = list(csv.DictReader(file))
    if Counter((r["id"], r["strategy"]) for r in entries) != Counter(outcomes.keys()):
        raise ValueError("검토표와 결과 파일의 문항·검색 방식이 일치하지 않습니다.")
    reviewed, matches, hits = Counter(), Counter(), Counter()
    for row in entries:
        arm = row["strategy"]
        outcome = outcomes[(row["id"], arm)]
        verdict = row["verdict"].strip().lower()
        if verdict not in {"", "match", "mismatch"}:
            raise ValueError(f"{row['id']}의 verdict에는 match 또는 mismatch를 입력하세요.")
        if outcome["evidence_rank"] is None:
            continue
        hits[arm] += 1
        if not verdict:
            continue
        if verdict == "match":
            cited = (row["cited_file"].strip(), row["cited_page"].strip())
            pages = {(d["source"], str(d["page"])) for d in outcome["top5"]}
            if cited not in pages or not row["cited_quote"].strip():
                raise ValueError(f"{row['id']}의 match 판정에는 반환된 파일·쪽수와 대조한 원문이 필요합니다.")
            matches[arm] += 1
        reviewed[arm] += 1
    for arm in ARMS:
        rate = "집계 대기"
        if hits[arm] and reviewed[arm] == hits[arm]:
            rate = f"{matches[arm] / hits[arm]:.1%}"
        elif not hits[arm]:
            rate = "분모 0"
        print(f"{arm:8}  검색 성공 {hits[arm]}  검토 {reviewed[arm]}  일치 {matches[arm]}  근거 일치율 {rate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", choices=DATASETS, default="pilot")
    parser.add_argument("--gold", type=Path, help="별도 평가셋 JSON 경로")
    parser.add_argument("--mode", choices=["offline", "api"], default="offline")
    parser.add_argument("--query-form", choices=["raw", "trim-cbt"], default="raw")
    parser.add_argument("--scope", choices=['all', 'pdf'], default='all', help="등록 자료 전부 또는 기존 PDF만 검색")
    parser.add_argument('--reuse-cached-pdf', action='store_true', help='기존 PDF 벡터를 재사용하며 PDF 본문 재전송을 막음')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="새 결과 폴더")
    mode.add_argument("--score-review", type=Path, help="results.json 및 검토한 review.csv가 있는 폴더")
    args = parser.parse_args()
    if args.score_review:
        score_reviews(args.score_review)
        return
    if args.gold is None:
        args.gold = args.project / "data/retrieval_eval" / DATASETS[args.dataset]
    if not args.gold.exists():
        parser.error(f"정답 근거 파일이 없습니다: {args.gold}. 교재 원문을 인용하므로 공개 저장소에는 포함하지 않았습니다. "
                     "같은 형식의 평가셋을 직접 만들어 --gold로 지정하세요.")
    if args.out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.out = args.project / "artifacts/retrieval_eval" / f"{args.dataset}-{args.mode}-{args.query_form}-{stamp}"
    if args.out.exists():
        parser.error("기존 결과를 보존하기 위해 새 결과 폴더 이름을 지정하세요.")
    sys.path.insert(0, str(args.project.resolve()))
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".retrieval-") as staging:
        complete = Path(staging) / "complete"
        write_results(report, complete)
        complete.rename(args.out)
    for arm, stat in report["summary"].items():
        print(f"{arm:8}  LocationHit@5 {stat['page_hits']}/{report['labeled_n']}  EvidenceHit@5 {stat['evidence_hits']}/{report['labeled_n']}")
    print(f"Labeled {report['labeled_n']}/{report['n']} | BM25 vs RRF {report['bm25_vs_rrf']}")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
