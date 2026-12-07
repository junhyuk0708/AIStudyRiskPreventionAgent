"""Synthetic developer checks and local timings, isolated from actual learner records."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import PROJECT_ROOT, Settings
from app.repositories.cbt_repository import CBTRepository
from app.services.cbt import CBTService
from app.services.cbt_materials import load_pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help="Opt in to at most seven live feedback requests")
    parser.add_argument("--cases", nargs="+", choices=("memorized_formula", "wrong_denominator", "revised_explanation",
                        "everyday_words", "unknown", "arithmetic_error", "precision_explanation"),
                        help="Only call the API for the named cases; others remain preparation steps")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "cbt_pilot_report.json")
    args = parser.parse_args()
    started = time.perf_counter()
    bank = load_pilot()
    load_seconds = time.perf_counter() - started
    run_dir = PROJECT_ROOT / "artifacts" / "cbt_pilot_runs" / uuid.uuid4().hex
    service = CBTService(CBTRepository(run_dir / "cbt.sqlite3"), bank)
    repo = service.repository
    report = {"purpose": "synthetic_developer_checks_not_learning_outcomes", "bank_version": bank.version,
              "origin": bank.origin, "load_seconds": round(load_seconds, 4), "cases": [], "session_ids": []}
    times = []

    def start(question_kind="definition", topic="recall", wrong=False):
        sid = repo.start("synthetic-pilot", bank)
        report["session_ids"].append(sid)
        while True:
            q = service.current(sid)
            target = q["kind"] == question_kind and q["topic"] == topic
            began = time.perf_counter()
            service.answer(sid, q["id"], (q["answer_index"] + int(target and wrong)) % len(q["choices"]))
            times.append(time.perf_counter() - began)
            if target:
                return sid
            service.next_question(sid)

    for _ in range(5):
        sid = start()
        repo.finish(sid)
    report["basic_grading_median_seconds"] = round(statistics.median(times), 4)
    report["basic_grading_max_seconds"] = round(max(times), 4)
    report["basic_api_calls"] = 0
    print(json.dumps({k: v for k, v in report.items() if k != "session_ids"}, ensure_ascii=False), flush=True)

    if args.api:
        from app.services.understanding_agent import APIAssessor
        settings = Settings.from_env(mode="api")
        report["model"] = settings.model

        class RecordedAssessor(APIAssessor):
            draft = None

            def __call__(self, context):
                result = super().__call__(context)
                self.draft = result.model_dump() if hasattr(result, "model_dump") else result
                return result

        def check(name, sid, answer, observations, actions, prompt=None):
            if args.cases and name not in args.cases:
                return None
            cid = service.submit_check(sid, answer, prompt, "followup" if prompt else "requested")
            assessor = RecordedAssessor(settings)
            assessed = service.run_check(cid, assessor)
            result = assessed["result"]
            ok = bool(result and result["observation"] in observations and result["action"] in actions)
            row = {"case": name, "ok": ok, "input": answer, "check_id": cid,
                   "expected_observations": observations, "expected_actions": actions,
                   "result": result, "draft_for_developer_review": assessor.draft, "error": assessed["error"]}
            report["cases"].append(row)
            print(json.dumps({"case": name, "ok": ok, "observation": result["observation"] if result else None,
                              "action": result["action"] if result else None,
                              "seconds": result["seconds"] if result else None,
                              "error": assessed["error"]}, ensure_ascii=False), flush=True)
            return result

        check("memorized_formula", start(), "TP를 TP+FN으로 나눠요. 공식을 외웠어요.",
              ["needs_clarification"], ["ask_followup"])
        revision_sid = start()
        confused = check("wrong_denominator", revision_sid, "모델이 양성이라고 한 것 전체가 재현율의 분모예요.",
                         ["concept_confusion"], ["review_material"])
        revised = check("revised_explanation", revision_sid, "실제 양성 전체가 기준이고, 놓친 양성도 실제 양성이어서 FN을 포함해요.",
                        ["criterion_explained"], ["practice_question"],
                        confused["followup_question"] if confused else "분모를 다시 설명해 주세요.")
        check("everyday_words", start(), "실제 정답이 양성인 애들 중 잡아낸 비율이고 놓친 애들도 전체에 넣어요.",
              ["criterion_explained"], ["practice_question"])
        check("unknown", start(), "모르겠어요.", ["needs_clarification"], ["ask_followup", "review_material"])
        if revised and revised["action"] == "practice_question":
            q = service.next_question(revision_sid, revised["question_id"])
            service.answer(revision_sid, q["id"], 0)
            arithmetic_sid = revision_sid
        else:
            arithmetic_sid = start("calculation", wrong=True)
        arithmetic_answer = "TP/(TP+FN)=50/55인데 0.833이에요." if bank.questions[0]["id"] == "203" else "TP/(TP+FN)=12/20인데 0.80이에요."
        check("arithmetic_error", arithmetic_sid, arithmetic_answer, ["calculation_check"], ["ask_followup", "review_material"])
        check("precision_explanation", start("formula", "precision"),
              "모델이 양성이라고 한 전체가 기준이고, 실제 음성이어도 양성으로 판정된 FP가 포함돼요.",
              ["criterion_explained"], ["practice_question"])

    report["ok"] = all(row["ok"] for row in report["cases"])
    report["sessions"] = [repo.export(sid) for sid in report["session_ids"]]
    report["live_api_calls"] = sum(event["payload"]["api_calls"] for s in report["sessions"]
                                   for event in s["events"] if event["kind"] == "feedback_call")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "live_api_calls": report["live_api_calls"], "report": str(args.output)}, ensure_ascii=False), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
