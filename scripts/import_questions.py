"""Parse the data literal as JSON5; never execute JavaScript from the source file."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json5

from app.config import PROJECT_ROOT, TOPICS
from app.services.rag import infer_topic


def import_bank(path: Path, output: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"\bconst\s+QUESTIONS\s*=\s*\[", text)
    if not match:
        raise ValueError("QUESTIONS 배열을 찾지 못했습니다.")
    items = json5.loads(text, start=match.end() - 1, consume_trailing=False)
    result, skipped = [], Counter()
    for item in items:
        if item.get("type") != "single" or len(item.get("choices", [])) != 4:
            skipped["not_four_choice_single"] += 1
            continue
        answer = item.get("answer", [])
        if len(answer) != 1 or type(answer[0]) is not int or not 0 <= answer[0] < 4:
            skipped["invalid_answer"] += 1
            continue
        topic = infer_topic(item["question"] + " " + item.get("explanation", ""))
        if topic not in TOPICS:
            skipped["outside_mvp_topics"] += 1
            continue
        explanation = item.get("explanation", "").strip()
        if len(explanation) < 8:
            skipped["insufficient_explanation"] += 1
            continue
        result.append({"id": f"imported-{item['id']}", "topic": topic, "difficulty": "intermediate",
                       "question": item["question"], "choices": item["choices"], "answer_index": answer[0],
                       "explanation": explanation, "evidence_quote": explanation,
                       "source": {"source": path.name, "page": 0, "source_kind": "question_bank", "original_id": item["id"]},
                       "origin": "imported", "chapter": item.get("chapter", ""), "difficulty_assumed": True})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"input": path.name, "total": len(items), "imported": len(result), "skipped": dict(skipped),
            "topic_counts": dict(Counter(q["topic"] for q in result)), "topic_mapping": "keyword heuristic; needs instructor review"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "questions.js")
    args = parser.parse_args()
    manifest = import_bank(args.input, PROJECT_ROOT / "data" / "questions" / "imported_questions.json")
    (PROJECT_ROOT / "data" / "import_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
