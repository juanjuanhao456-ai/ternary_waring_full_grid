"""Reaudit every v8 case from its saved full-grid terms and frozen input."""

import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "v7"))

from audit import audit_one  # noqa: E402

MANIFEST = ROOT / "data" / "v8" / "manifest.json"
INPUTS = ROOT / "data" / "v8" / "inputs"
RESULTS = ROOT / "results" / "v8_stress"


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verified, failures, non_success = [], [], []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        try:
            raw = (INPUTS / f"{case_id}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Frozen input digest mismatch")
            source = json.loads(raw)
            result = json.loads((RESULTS / "cases" / f"{case_id}.json").read_text(
                encoding="utf-8"))
            if result["status"] != "success":
                non_success.append({"case_id": case_id, "status": result["status"]})
                continue
            verified.append(audit_one(source, result))
        except Exception as error:
            failures.append({"case_id": case_id, "error": str(error)})
    by_group: dict[str, Counter] = defaultdict(Counter)
    for row in verified:
        by_group[row["group"]][row["chart"]] += 1
    report = {"planned": manifest["planned"], "verified_successes": len(verified),
              "non_successes": non_success, "audit_failures": failures,
              "audit_passed": not failures and len(verified) + len(non_success) == manifest["planned"],
              "by_group_and_chart": {key: dict(value) for key, value in by_group.items()},
              "max_moment_residual": max((r["moment_residual"] for r in verified), default=None),
              "max_ordinary_relative_residual": max(
                  (r["ordinary_relative_residual"] for r in verified), default=None),
              "median_solver_seconds": statistics.median(
                  [r["runtime_seconds"] for r in verified]) if verified else None,
              "max_solver_seconds": max(
                  (r["runtime_seconds"] for r in verified), default=None)}
    if (report["max_moment_residual"] is not None and
            not math.isfinite(report["max_moment_residual"])):
        report["audit_passed"] = False
    (RESULTS / "audit.json").write_text(
        json.dumps({"report": report, "verified_cases": verified},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
