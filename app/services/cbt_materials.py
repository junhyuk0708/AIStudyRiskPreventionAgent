"""Versioned CBT questions and explicit topic-to-source links; never execute source JavaScript."""
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
import random

from app.config import PROJECT_ROOT

PILOT_QUESTIONS = {
    "203": ("recall", "definition", "recall-definition"),
    "499": ("recall", "calculation", "recall-50-10-5-100"),
    "127": ("precision", "formula", "precision-formula"),
    "218": ("precision", "definition", "precision-definition"),
}
TOPIC_LABELS = {"recall": "재현율", "precision": "정밀도"}
CHECK_PROMPTS = {
    "recall": "재현율에서 분모는 어떤 대상 전체인가요? 놓친 양성인 FN이 분모에 포함되는 이유도 한두 문장으로 설명해 주세요.",
    "precision": "정밀도에서 분모는 어떤 대상 전체인가요? 잘못 양성으로 예측한 FP가 분모에 포함되는 이유도 한두 문장으로 설명해 주세요.",
}


@dataclass
class PilotBank:
    version: str
    origin: str
    questions: list[dict]
    materials: list[dict]
    topics: list[str] = field(default_factory=list)
    concepts: list[dict] = field(default_factory=list)
    selection: dict = field(default_factory=dict)
    practice_questions: list[dict] = field(default_factory=list)

    def snapshot(self):
        return asdict(self)

    def question(self, question_id):
        return next(q for q in self.questions if q["id"] == question_id)


CHAPTER_LABELS = {
    "1-1": "1-1 · AI와 기계학습 기초", "1-2": "1-2 · 기계학습 방법론",
    "2-1": "2-1 · 자연어 처리 기본", "2-2": "2-2 · 텍스트 파운데이션 모델",
    "3-1": "3-1 · 딥러닝과 이미지 모델", "3-2": "3-2 · 이미지 파운데이션 모델",
    "4-1": "4-1 · LangChain", "4-2": "4-2 · Agent 모델",
    "5-1": "5-1 · 리소스 효율적 학습", "5-2": "5-2 · AI 모델 활용",
    "test2": "기존 평가 · 혼합 범위", "GPT대비": "GPT 대비 · 혼합 범위", "기타": "기타",
}
TYPE_LABELS = {"single": "단일 선택", "multi": "복수 선택", "order": "순서 배열", "short": "단답", "essay": "서술"}


def topic_label(topic):
    return TOPIC_LABELS.get(topic, CHAPTER_LABELS.get(topic, topic))


def question_type(question):
    return question.get("type", "single")


def understanding_topics(question):
    return question.get("understanding_topics", [question["topic"]] if question["topic"] in CHECK_PROMPTS else [])


def canonical_topic(topic):
    return {"재현율 계산": "recall", "정밀도 계산": "precision"}.get(topic, topic)


def materials_for(question, bank, topic=None):
    topic = topic or question["topic"]
    if topic not in understanding_topics(question):
        return []
    ids = question.get("material_ids")
    if ids is None:  # Original four-question snapshots.
        return list(bank.materials) if topic in CHECK_PROMPTS else []
    return [m for m in bank.materials if m["id"] in ids and topic in m.get("topics", [topic])]


def supports_understanding(question, bank):
    return question.get("understanding_enabled", True) and any(
        materials_for(question, bank, topic) for topic in understanding_topics(question))


def check_prompt(question, topic=None):
    topic = topic or question["topic"]
    return CHECK_PROMPTS.get(topic, f"‘{topic_label(topic)}’에서 이 문제를 판단한 기준은 무엇인가요? "
                                   "답을 고른 이유나 헷갈리는 점을 자기 말로 한두 문장 적어 주세요.")


def question_topics(question):
    return question.get("topics", [topic_label(question["topic"])])


def filter_questions(bank, *, chapter=None, topic=None, types=None, exclude_groups=(), coach_only=False):
    excluded = set(exclude_groups)
    return [q for q in bank.questions if (chapter is None or q.get("chapter", "기타") == chapter)
            and (topic is None or topic in question_topics(q))
            and (types is None or question_type(q) in types) and q["group"] not in excluded
            and (not coach_only or supports_understanding(q, bank))]


def select_bank(bank, *, chapter=None, topic=None, types=None, count=20, shuffle=False, exclude_groups=(), coach_only=False):
    pool = filter_questions(bank, chapter=chapter, topic=topic, types=types, exclude_groups=exclude_groups, coach_only=coach_only)
    unique, seen = [], set()
    for question in pool:
        if question["group"] not in seen:
            unique.append(question)
            seen.add(question["group"])
    if type(count) is not int or count < 1:
        raise ValueError("이번에 풀 문항 수를 1 이상으로 선택해 주세요.")
    if not unique:
        raise ValueError("선택한 조건에 남은 문제가 없습니다. 범위를 바꾸거나 이미 푼 문제를 포함해 주세요.")
    if shuffle:
        random.SystemRandom().shuffle(unique)
    selected = unique[:count]
    return replace(bank, questions=selected,
                   practice_questions=bank.practice_questions or [q for q in bank.questions if supports_understanding(q, bank)],
                   selection={"chapter": chapter, "topic": topic, "coach_only": coach_only,
                              "types": types or list(TYPE_LABELS), "count": len(selected), "shuffle": shuffle})


def load_catalog(root: Path = PROJECT_ROOT) -> PilotBank:
    """Import all original question types, with the provided topic mapping only."""
    from app.services.cbt_grading import validate_question

    folder = root / "ChatGPT_result"
    html_files = sorted(folder.glob("*원본684*.html"))
    if not html_files:
        return load_pilot(root)
    if len(html_files) != 1:
        raise ValueError("원본684 CBT HTML은 하나만 선택해 주세요.")
    path = html_files[0]
    html_bytes = path.read_bytes()
    html = html_bytes.decode("utf-8-sig")
    data, related = read_json_constant(html, "DATA"), read_json_constant(html, "RELATED")
    originals = {str(q["id"]): q for q in data["questions"]}
    if len(originals) != len(data["questions"]) or not originals:
        raise ValueError("문항 ID가 중복되거나 문제은행이 비어 있습니다.")
    mapped = {}
    for row in related["questions"]:
        original = originals.get(str(row["id"]))
        if not original or any(original[k] != row[k] for k in ("question", "choices", "answer", "explanation")):
            raise ValueError("토픽 연결표와 원본 문항이 일치하지 않습니다.")
        mapped[str(row["id"])] = list(row["matchedTopics"])
    supported = {**PILOT_QUESTIONS, "508": PILOT_QUESTIONS["127"], "544": PILOT_QUESTIONS["499"]}
    questions = []
    for qid, raw in originals.items():
        validate_question(raw)
        tags = mapped.get(qid, [])
        normalized = lambda s: re.sub(r"\s+", "", s.replace("`", ""))
        content = [normalized(raw["question"]), [normalized(c) for c in raw["choices"]], raw["answer"]]
        group = "exact-" + hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()[:24]
        topic, kind, group = supported.get(qid, (tags[0] if tags else raw["chapter"], raw["type"], group))
        questions.append({"id": qid, "chapter": raw["chapter"], "type": raw["type"], "topic": topic,
                          "understanding_enabled": qid in supported,
                          "topics": tags, "kind": kind, "group": group, "question": raw["question"],
                          "choices": raw["choices"], "answer": raw["answer"],
                          "answer_index": raw["answer"][0] if raw["type"] == "single" else None,
                          "explanation": raw["explanation"], "source": path.name, "source_set": raw.get("source", "")})
    materials, md_bytes = [], b""
    md_files = sorted(folder.glob("1-1*.md"))
    if len(md_files) == 1:
        md_bytes = md_files[0].read_bytes()
        lines = md_bytes.decode("utf-8-sig").splitlines()
        for material_id, heading in (("confusion_matrix", "## 6-1."), ("precision", "## 6-3."),
                                     ("recall", "## 6-4."), ("comparison", "## 13-5.")):
            body, start, end = _section(lines, heading)
            materials.append({"id": material_id, "title": body.splitlines()[0].lstrip("# "), "text": body,
                              "source": md_files[0].name, "line_start": start, "line_end": end})
    for material in materials:
        material["topics"] = ["recall", "precision"]
    cards = {}
    for card in data.get("concepts", []):
        topic = canonical_topic(card["topic"])
        if topic in cards:
            raise ValueError("같은 토픽의 개념 카드가 중복됐습니다.")
        if not card.get("core", "").strip():
            continue
        material = {"id": "concept-" + hashlib.sha256(topic.encode()).hexdigest()[:16],
                    "title": card["topic"], "topics": [topic], "source": path.name + " · 기존 개념 카드",
                    "text": "\n".join([card["core"], *card.get("points", []), card.get("formula", ""), card.get("exam", "")])}
        with_evidence_options(material)  # Reject a card without a usable source sentence.
        materials.append(material)
        cards[topic] = material
    for question in questions:
        topics = list(dict.fromkeys(canonical_topic(t) for t in question["topics"]))
        linked = [t for t in topics if t in cards]
        legacy_ids = [m["id"] for m in materials if m["id"] in {"confusion_matrix", "recall", "precision", "comparison"}]
        if question["id"] in supported and len(legacy_ids) == 4:
            linked = list(dict.fromkeys([question["topic"], *linked]))
        question["understanding_topics"] = linked
        question["material_ids"] = [cards[t]["id"] for t in linked if t in cards]
        if any(t in CHECK_PROMPTS for t in linked):
            question["material_ids"].extend(legacy_ids)
        question["understanding_enabled"] = bool(linked)
        if linked:
            question["topic"] = linked[0]
    version = "catalog-v2-" + hashlib.sha256(html_bytes + b"\0" + md_bytes).hexdigest()
    return PilotBank(version, "ChatGPT 스킬·기존 CBT 문제은행", questions, materials,
                     list(data.get("topics", [])), list(data.get("concepts", [])))


def read_json_constant(html: str, name: str):
    match = re.search(r"\bconst\s+" + re.escape(name) + r"\s*=\s*", html)
    if not match:
        raise ValueError(f"CBT에 {name} 데이터가 없습니다.")
    return json.JSONDecoder().raw_decode(html, match.end())[0]


def _section(lines, heading):
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise ValueError(f"학습자료의 절을 찾을 수 없습니다: {heading}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip(), start + 1, end


def load_pilot(root: Path = PROJECT_ROOT) -> PilotBank:
    folder = root / "ChatGPT_result"
    html_files = sorted(folder.glob("*원본684*.html"))
    md_files = sorted(folder.glob("1-1*.md"))
    if not html_files and not md_files:
        sample = json.loads((PROJECT_ROOT / "data" / "pilots" / "precision_recall_sample.json").read_text(encoding="utf-8"))
        return PilotBank(**sample)
    if len(html_files) != 1 or len(md_files) != 1:
        raise ValueError("정밀도·재현율 실험에는 원본684 CBT HTML과 1-1 Markdown이 각각 하나 필요합니다.")
    html_path, md_path = html_files[0], md_files[0]
    html_bytes, md_bytes = html_path.read_bytes(), md_path.read_bytes()
    version = hashlib.sha256(html_bytes + b"\0" + md_bytes).hexdigest()
    raw = read_json_constant(html_bytes.decode("utf-8-sig"), "DATA")
    questions = []
    for question_id, (topic, kind, group) in PILOT_QUESTIONS.items():
        matches = [q for q in raw["questions"] if str(q["id"]) == question_id]
        if len(matches) != 1:
            raise ValueError(f"CBT 문항 ID가 누락되거나 중복됐습니다: {question_id}")
        q = matches[0]
        choices, answer = q["choices"], q["answer"]
        if (q["type"] != "single" or len(choices) not in (4, 5) or len(answer) != 1
                or type(answer[0]) is not int or not 0 <= answer[0] < len(choices)
                or any(not isinstance(c, str) or not c.strip() for c in choices)
                or not q["question"].strip() or not q["explanation"].strip()):
            raise ValueError(f"CBT 문항 형식을 확인해 주세요: {question_id}")
        questions.append({"id": question_id, "topic": topic, "kind": kind, "group": group,
                          "question": q["question"], "choices": choices, "answer_index": answer[0],
                          "explanation": q["explanation"], "source": html_path.name})
    lines = md_bytes.decode("utf-8-sig").splitlines()
    materials = []
    for material_id, heading in (("confusion_matrix", "## 6-1."), ("precision", "## 6-3."),
                                 ("recall", "## 6-4."), ("comparison", "## 13-5.")):
        body, start, end = _section(lines, heading)
        materials.append({"id": material_id, "title": body.splitlines()[0].lstrip("# "),
                          "text": body, "source": md_path.name, "line_start": start, "line_end": end})
    return PilotBank(version, "ChatGPT 스킬·기존 CBT 자료", questions, materials)


def available_questions(bank: PilotBank, attempts: list[dict], topic: str | None = None):
    used = {a["group"] for a in attempts}
    return [q for q in bank.questions if q["group"] not in used and (topic is None or q["topic"] == topic)]


def with_evidence_options(material):
    options = []
    for i, line in enumerate(material["text"].splitlines()):
        text = line.strip()
        if len(text) < 8 or text.startswith(("#", "```", "$$")) or re.fullmatch(r"[|:\s-]+", text):
            continue
        options.append({"id": f"{material['id']}:{i + 1}", "text": text})
    if not options:
        raise ValueError("인용 가능한 자료 문장이 없습니다.")
    return {**material, "evidence_options": options}


def repeated_errors(attempts: list[dict], topic: str) -> bool:
    # A suggestion rule, not an inference about why the student was wrong.
    recent = [a for a in attempts if topic in a.get("understanding_topics", [a["topic"]])][-5:]
    return len({a["group"] for a in recent if a["correct"] is False}) >= 2
