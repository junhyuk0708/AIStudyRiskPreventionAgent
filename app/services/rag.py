from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP, RETRIEVER_K, Settings, TOPIC_KEYWORDS, TOPICS
from app.services.api_connection import embedding_client


def infer_topic(text: str) -> str:
    lower = text.casefold().replace("‑", "-")
    # Specific sampling names outweigh repeated generic chapter headers like 'decoding'.
    if re.search(r"\btop[-_\s]+[kp]\b|\bnucleus\b", lower):
        return "top_k_top_p"
    counts = {topic: sum(lower.count(word) for word in words) for topic, words in TOPIC_KEYWORDS.items()}
    return max(counts, key=counts.get) if any(counts.values()) else "unknown"


def terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[가-힣]+", text.lower())
    # Character bigrams allow Korean inflections without downloading a tokenizer.
    return words + [word[i:i + 2] for word in words if re.search(r"[가-힣]", word) for i in range(len(word) - 1)]


class LocalHashEmbeddings(Embeddings):
    """Deterministic lexical demo vectors, not a semantic embedding model."""
    dimensions = 512

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word, count in Counter(terms(text)).items():
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "little") % self.dimensions] += (1 if digest[4] % 2 else -1) * (1 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def load_materials(paths: list[Path]) -> tuple[list[Document], list[str]]:
    docs, warnings = [], []
    files = sorted({file.resolve() for path in paths for file in (path.rglob("*") if path.is_dir() else [path]) if file.is_file() and file.suffix.lower() in {".pdf", ".md", ".txt"}})
    for file in files:
        kind = "sample" if file.name.startswith("sample_") else "lecture"
        extraction = "text"
        if file.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            cache_path = file.with_suffix(".ocr.json")
            cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else None
            if cache and cache.get("source_sha256") == hashlib.sha256(file.read_bytes()).hexdigest():
                pages = [(item["page"], item["text"]) for item in cache["pages"]]
                extraction = cache["method"]
            else:
                pages = [(index + 1, page.extract_text() or "") for index, page in enumerate(PdfReader(file).pages)]
        else:
            pages = [(0, file.read_text(encoding="utf-8-sig"))]
        for page, content in pages:
            if not content.strip():
                warnings.append(f"{file.name}, page {page}: 텍스트 없음 (스캔 PDF는 OCR 필요)")
                continue
            page_kind = "exercise" if re.search(r"확인\s*문제|연습\s*문제", content[:80]) else kind
            docs.append(Document(page_content=content, metadata={
                "source": file.name, "page": page, "topic": infer_topic(content),
                "source_kind": page_kind, "document_key": hashlib.sha256(str(file).encode()).hexdigest()[:16],
                "extraction": extraction,
            }))
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                             separators=["\n\n", "\n", ". ", " ", ""])
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        if chunk.metadata["topic"] == "unknown":
            chunk.metadata["topic"] = infer_topic(chunk.page_content)
    return chunks, warnings


def question_documents(questions: list[dict]) -> list[Document]:
    return [Document(
        page_content=f"{q['question']}\n정답: {q['choices'][q['answer_index']]}\n해설: {q['explanation']}",
        metadata={"source": q["source"]["source"], "page": q["source"].get("page", 0),
                  "topic": q["topic"], "source_kind": "question_bank", "question_id": q["id"]},
    ) for q in questions]


def as_evidence(doc: Document) -> dict:
    return {"text": doc.page_content, **doc.metadata}


def format_evidence(docs: list[dict]) -> str:
    return "\n\n".join(f"[Source: {d['source']}, page {d['page']}, kind {d.get('source_kind', 'lecture')}]\n{d['text']}" for d in docs)


class MaterialIndex:
    def __init__(self, settings: Settings):
        from chromadb.config import Settings as ChromaSettings
        from langchain_chroma import Chroma
        self.mode = settings.mode
        if settings.mode == "api":
            embeddings = embedding_client(settings)
            identity = f"{settings.embedding_model}:{settings.base_url or 'openai'}"
        else:
            embeddings = LocalHashEmbeddings()
            identity = "local-hash-512-v1"
        suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
        self.directory = settings.data_dir / "chroma" / f"{settings.mode}-{suffix}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(collection_name="study_materials", embedding_function=embeddings,
                            persist_directory=str(self.directory),
                            client_settings=ChromaSettings(anonymized_telemetry=False))

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    def build(self, paths: list[Path], questions: list[dict] | None = None) -> dict:
        docs, warnings = load_materials(paths)
        docs += question_documents(questions or [])
        if not docs:
            raise ValueError("색인할 자료가 없습니다. PDF/MD/TXT 또는 문제은행을 추가하세요.")
        keyed = {}
        for doc in docs:
            identity = json.dumps(doc.metadata, sort_keys=True, ensure_ascii=False) + doc.page_content
            keyed[hashlib.sha256(identity.encode()).hexdigest()] = doc
        existing = set(self.store.get(include=[])["ids"])
        new = [key for key in keyed if key not in existing]
        for offset in range(0, len(new), 64):
            batch = new[offset:offset + 64]
            self.store.add_documents([keyed[key] for key in batch], ids=batch)
        # Only remove obsolete derived chunks after every new batch succeeded.
        stale = sorted(existing - keyed.keys())
        for offset in range(0, len(stale), 500):
            self.store.delete(ids=stale[offset:offset + 500])
        manifest = {"chunks": len(keyed), "added": len(new), "removed": len(stale), "warnings": warnings}
        (self.directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    def search(self, query: str, topic: str | None = None, k: int = RETRIEVER_K) -> list[dict]:
        if not query.strip() or self.count() == 0:
            return []
        if topic and topic not in TOPICS:
            raise ValueError("지원하지 않는 주제입니다.")
        # Prefer lecture/sample material; bank explanations are a labelled fallback.
        if k < 1:
            return []
        scope = {"$and": [{"topic": topic}, {"source_kind": {"$ne": "exercise"}}]} if topic else {"source_kind": {"$ne": "exercise"}}
        candidates = self.store.similarity_search(query, k=max(k * 8, 32), filter=scope)
        query_terms = set(terms(query))
        ranked = []
        for vector_rank, doc in enumerate(candidates):
            if doc.metadata.get("source_kind") == "exercise":
                # Unsolved multiple-choice distractors are not explanatory evidence.
                continue
            overlap = len(query_terms & set(terms(doc.page_content)))
            if overlap == 0 and self.mode == "offline":
                continue
            priority = {"lecture": 2, "sample": 1, "question_bank": 0}.get(doc.metadata.get("source_kind"), 0)
            ranked.append((priority, overlap, vector_rank, doc))
        lexical_order = sorted(range(len(ranked)), key=lambda i: ranked[i][1], reverse=True)
        lexical_rank = {index: rank for rank, index in enumerate(lexical_order)}
        fused = [(item[0], 1 / (60 + item[2]) + 1 / (60 + lexical_rank[index]), item[3]) for index, item in enumerate(ranked)]
        fused.sort(key=lambda item: (item[0], item[1]), reverse=True)
        unique = []
        for _, _, doc in fused:
            text = re.sub(r"\W+", "", doc.page_content.casefold())
            if any(SequenceMatcher(None, text, previous).ratio() >= .90 for previous, _ in unique):
                continue
            unique.append((text, doc))
        selected = [doc for _, doc in unique[:k]]
        supplements = [doc for _, doc in unique if doc.metadata.get("source_kind") == "sample"]
        if k > 1 and supplements and not any(doc.metadata.get("source_kind") == "sample" for doc in selected):
            selected = selected[:k - 1] + [supplements[0]]
        return [as_evidence(doc) for doc in selected]
