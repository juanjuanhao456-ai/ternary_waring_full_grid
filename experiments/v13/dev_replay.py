"""Replay only the three public v12 failures while designing v13."""

import json
from pathlib import Path

from solve import solve_case

ROOT = Path(__file__).resolve().parents[2]
CASES = (
    "broad_d10_pseudo_grid_r6_i01",
    "broad_d12_pseudo_grid_r6_i00",
    "broad_d12_pseudo_grid_r6_i01",
)
OUTPUT = ROOT / "results" / "v13_dev"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for case_id in CASES:
        row = json.loads((ROOT / "data" / "v12" / "inputs" /
                          f"{case_id}.json").read_text(encoding="utf-8"))
        result = solve_case(row)
        (OUTPUT / f"{case_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n", encoding="utf-8")
        print(case_id, result["status"], result.get("terms"),
              result.get("refinement"), result["runtime_seconds"],
              flush=True)


if __name__ == "__main__":
    main()
