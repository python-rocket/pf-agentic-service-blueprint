"""Run an eval set against real models and print a scorecard.

    python -m evals.run coach_assistant_scope
    MODEL_SCREEN=gpt-4o python -m evals.run coach_assistant_scope   # compare a different model on the same cases

Each case runs through the real runner (scope, consent, redaction, limits), so the eval tests what production
runs. The checks are code, not opinions. The production version also syncs cases to LangSmith and adds an LLM judge
with a rubric for free-text outputs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from blueprint.models import ROLES
from blueprint.runner import run_task

DATASETS = Path(__file__).parent / "datasets"


def run_scope(cases: list[dict]) -> list[dict]:
    results = []
    for i, case in enumerate(cases):
        started = time.monotonic()
        r = run_task("coach_assistant", {"message": case["message"]}, practice_id="p1", acting_coach_id="coach1",
                     trigger="eval", thread_id=f"eval-{i}")
        in_scope = r.output["in_scope"] if r.output else r.status == "waiting_for_approval"
        results.append({"id": case["id"], "pass": r.status != "failed" and in_scope == case["expect_in_scope"],
                        "status": r.status, "in_scope": in_scope, "seconds": round(time.monotonic() - started, 1),
                        "error": r.error})
    return results


RUNNERS = {"coach_assistant_scope": run_scope}


def main(name: str) -> None:
    cases = json.loads((DATASETS / f"{name}.json").read_text())
    results = RUNNERS[name](cases)
    passed = sum(r["pass"] for r in results)
    print(f"{name}  models={ROLES}")
    for r in results:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['id']:<16} in_scope={r['in_scope']!s:<5} {r['seconds']}s"
              + (f"  {r['error']}" if r["error"] else ""))
    print(f"{passed}/{len(results)} passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "coach_assistant_scope")
