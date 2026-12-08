"""Measure how often ClaimPilot makes the right call.

    python -m evals.run_evals                 # offline rule-based baseline
    python -m evals.run_evals --llm gemini    # the real AI agent
    python -m evals.run_evals --llm gemini --only E21,E22 --delay 15

Each case runs on a fresh copy of the sample database, so results are repeatable.
A case passes when BOTH the final status and the payout match the expected values.
Results are saved to evals/results_<llm>.json.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import date
from pathlib import Path

from claimpilot.llm import make_llm
from claimpilot.service import ClaimService

HERE = Path(__file__).resolve().parent
EVAL_TODAY = date(2026, 12, 7)     # fixed "today" so date checks never drift


def run(provider: str, only: set[str] | None, delay: float) -> dict:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if only:
        cases = [c for c in cases if c["id"] in only]
    llm = make_llm(provider)
    rows, passed = [], 0

    print(f"\nRunning {len(cases)} eval cases with brain = {llm.name}\n")
    print(f"{'ID':<5}{'expected':<24}{'got':<24}{'ok':<4} test")
    print("-" * 90)
    for i, case in enumerate(cases):
        with tempfile.TemporaryDirectory() as tmp:
            service = ClaimService(db_path=str(Path(tmp) / "eval.db"), llm=llm, reset_db=True, today=EVAL_TODAY)
            started = time.time()
            try:
                result = service.submit_claim(case["policy_id"], case["claim_type"], case["amount"],
                                              date.fromisoformat(case["date"]), case["description"])
                got_status, got_payout = result.status.value, result.payout
                detail = result.to_dict()
            except Exception as exc:          # an API error counts as a failure, but keep going
                got_status, got_payout, detail = "ERROR", -1, {"error": str(exc)}
            service.db.conn.close()

        ok = got_status == case["expected_status"] and got_payout == case["expected_payout"]
        passed += ok
        expected = f"{case['expected_status']} ₹{case['expected_payout']:,}"
        got = f"{got_status} ₹{got_payout:,}"
        print(f"{case['id']:<5}{expected:<24}{got:<24}{'✅' if ok else '❌':<4} {case['tests']}")
        rows.append({"id": case["id"], "ok": ok, "expected_status": case["expected_status"],
                     "expected_payout": case["expected_payout"], "got_status": got_status,
                     "got_payout": got_payout, "seconds": round(time.time() - started, 1), "detail": detail})
        if delay and i < len(cases) - 1:
            time.sleep(delay)                 # stay inside free-tier rate limits

    accuracy = passed / len(cases) if cases else 0.0
    print("-" * 90)
    print(f"Accuracy: {passed}/{len(cases)} = {accuracy:.0%}\n")
    report = {"llm": llm.name, "passed": passed, "total": len(cases), "accuracy": accuracy, "cases": rows}
    out = HERE / f"results_{llm.name}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved details to {out.name}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="mock", help="mock or gemini")
    parser.add_argument("--only", default="", help="comma-separated case ids, e.g. E21,E22")
    parser.add_argument("--delay", type=float, default=None,
                        help="seconds to wait between cases (default: 0 for mock, 6 for gemini)")
    args = parser.parse_args()
    delay = args.delay if args.delay is not None else (0 if args.llm == "mock" else 6)
    only = {x.strip().upper() for x in args.only.split(",") if x.strip()} or None
    run(args.llm, only, delay)


if __name__ == "__main__":
    main()
