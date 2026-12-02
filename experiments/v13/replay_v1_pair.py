"""Replay v13 on the two frozen d=12 v1 greedy-pruning hard cases."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "v13"))

from audit_compare import audit_success  # noqa: E402
from solve import solve_case  # noqa: E402

IDS = ("fresh_d12_r3_generic_i00", "fresh_d12_r4_generic_i00")
OUTPUT = ROOT / "results" / "v13_replay_v1"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = []
    for case_id in IDS:
        path = ROOT / "data" / "v1" / "inputs" / f"{case_id}.json"
        raw = path.read_bytes()
        source = json.loads(raw)
        # The solver receives no construction nodes or planted weights.
        row = {"case_id": source["case_id"], "degree": source["degree"],
               "group": source["group"],
               "construction_terms": source["planted_terms"],
               "numerical_rank_lower_bound": source["numerical_rank_lower_bound"],
               "ordinary_coefficients": source["ordinary_coefficients"]}
        result = solve_case(row)
        audit = audit_success(row, result) if result["status"] == "success" else None
        (OUTPUT / f"{case_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n", encoding="utf-8")
        report.append({"case_id": case_id, "input_sha256": hashlib.sha256(raw).hexdigest(),
                       "status": result["status"], "terms": result.get("terms"),
                       "construction_terms": row["construction_terms"],
                       "runtime_seconds": result["runtime_seconds"], "audit": audit})
        print(case_id, result["status"], result.get("terms"), flush=True)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2,
                   allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
