"""Four opt-in synthetic checks of the expanded CBT coach, in a separate developer database."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import PROJECT_ROOT, Settings
from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_materials import load_catalog, select_bank, supports_understanding, understanding_topics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help="Make at most four paid feedback requests")
    parser.add_argument("--cases", nargs="+", choices=["memorized", "revised", "one_hot_confusion", "rag_unknown"])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "cbt_coach_report.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    bank = load_catalog()
    run_dir = PROJECT_ROOT / "artifacts" / "cbt_coach_runs" / uuid.uuid4().hex
    service = CBTService(CBTRepository(run_dir / "cbt.sqlite3"), bank)
    supported = [q for q in bank.questions if supports_understanding(q, bank)]
    report = {"purpose": "synthetic_developer_checks_not_learning_outcomes", "bank_version": bank.version,
              "supported_questions": len(supported), "topics": len({t for q in supported for t in understanding_topics(q)}),
              "cases": [], "sessions": []}

    def start(qid):
        q = bank.question(qid)
        selected = replace(select_bank(bank, coach_only=True), questions=[q])
        sid = service.repository.start("synthetic-coach-" + qid, selected)
        service.answer(sid, qid, q["answer_index"])
        report["sessions"].append(sid)
        return sid

    if args.api:
        from app.services.understanding_agent import APIAssessor

        class RecordedAssessor(APIAssessor):
            draft = None

            def __call__(self, context):
                result = super().__call__(context)
                self.draft = result.model_dump() if hasattr(result, "model_dump") else result
                return result

        settings = Settings.from_env(mode="api")
        report["model"] = settings.model

        def check(name, sid, answer, observation, actions, prompt=None):
            if args.cases and name not in args.cases:
                return None
            cid = service.submit_check(sid, answer, prompt, "followup" if prompt else "requested")
            assessor = RecordedAssessor(settings)
            checked = service.run_check(cid, assessor)
            result = checked["result"]
            ok = bool(result and result["observation"] == observation and result["action"] in actions)
            report["cases"].append({"case": name, "ok": ok, "input": answer, "expected_observation": observation,
                                    "expected_actions": actions, "result": result, "error": checked["error"],
                                    "draft_for_developer_review": assessor.draft})
            print(json.dumps({"case": name, "ok": ok, "status": checked["status"], "error": checked["error"],
                              "action": result["action"] if result else None,
                              "seconds": result["seconds"] if result else None}, ensure_ascii=False), flush=True)
            return checked

        sid = start("2")
        first = check("memorized", sid, "고객을 묶는 게 정답이라고 외웠어요. 왜 그런지는 모르겠어요.",
                      "needs_clarification", ["ask_followup", "review_material"])
        revised = check("revised", sid, "정답 라벨이 주어지지 않은 고객들을 구매 패턴이 비슷한 것끼리 묶는 거라 비지도학습이에요.",
                        "criterion_explained", ["practice_question"],
                        first["result"]["followup_question"] if first and first["result"] else "분류 기준을 자기 말로 설명해 주세요.")
        if revised and revised["result"] and revised["result"]["action"] == "practice_question":
            q = service.start_practice(sid, revised["id"])
            service.answer(sid, q["id"], q["answer_index"])
            report["practice_result"] = [e["payload"] for e in service.repository.events(sid, "practice_result")]
        check("one_hot_confusion", start("5"), "원핫은 비슷한 단어일수록 벡터가 가깝고, 임베딩은 단어마다 딱 한 위치만 1인 벡터예요.",
              "concept_confusion", ["review_material"])
        check("rag_unknown", start("15"), "검색과 생성의 차이를 모르겠어요.",
              "needs_clarification", ["ask_followup", "review_material"])

    report["ok"] = all(row["ok"] for row in report["cases"])
    report["sessions"] = [service.repository.export(sid) for sid in report["sessions"]]
    report["live_api_calls"] = sum(e["payload"]["api_calls"] for s in report["sessions"] for e in s["events"] if e["kind"] == "feedback_call")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "live_api_calls": report["live_api_calls"], "report": str(args.output)}, ensure_ascii=False), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
