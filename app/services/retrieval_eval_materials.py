"""Read fixed evaluation sources, preserving PDF pages and Markdown section start lines."""
from pathlib import Path
import hashlib
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.services.rag import infer_topic, load_materials


def markdown_sections(path, chapters):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    # Keep physical line numbers even when a worked quiz or interview answer is skipped.
    skip_level = None
    for i, line in enumerate(lines):
        header = re.match(r"^(#{1,6})\s", line)
        if header:
            level = len(header[1])
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and re.search(r"면접|확인\s*문제|연습\s*문제|기출\s*문제|퀴즈|예상\s*질문", line):
                skip_level = level
        if (skip_level is not None and (not header or len(header[1]) >= 3)) or re.search(
                r"확인\s*문제|연습\s*문제|기출\s*문제|CBT\s*문항|정답\s*[:：]|정답은\s*\d+번", line):
            lines[i] = ""
    headings = [(i, line) for i, line in enumerate(lines) if re.match(r"^#{1,2} ", line)]
    enabled = False
    for j, (i, line) in enumerate(headings):
        if line.startswith("# "):
            match = re.match(r"^# (\d+)(?:\.|부\.)\s", line)
            enabled = bool(match and chapters[0] <= int(match[1]) <= chapters[1])
        if enabled:
            end = headings[j + 1][0] if j + 1 < len(headings) else len(lines)
            if any(s.strip() and s.strip() != "---" for s in lines[i + 1:end]):
                yield i + 1, "\n".join(lines[i:end]).strip()


def read_sources(root, specs):
    pdfs, notes = [], []
    for spec in specs.values():
        path = (root / spec['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"등록한 원본 자료를 확인하세요. {path.name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f"등록한 자료와 판본이 다릅니다. {path.name}")
        if path.suffix.lower() == '.pdf':
            pdfs.append(path)
        elif path.suffix.lower() == '.md' and 'theory_chapters' in spec:
            doc_key = hashlib.sha256(str(path).encode()).hexdigest()[:16]
            for line, text in markdown_sections(path, spec['theory_chapters']):
                notes.append(Document(page_content=text, metadata={
                    'source': path.name, 'page': line, 'source_kind': 'lecture', 'topic': infer_topic(text),
                    'document_key': doc_key, 'extraction': 'markdown_section_line',
                }))
        else:
            raise ValueError(f"지원하지 않는 평가 자료입니다. {path.name}")
    docs, warnings = load_materials(pdfs)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                             separators=["\n\n", "\n", ". ", " ", ""])
    docs.extend(splitter.split_documents(notes))
    return docs, warnings


def position(source, number):
    return f"절 {number}행" if Path(source).suffix.lower() == '.md' else f"{number}쪽"
