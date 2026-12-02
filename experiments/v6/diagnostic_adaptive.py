"""Audit an adaptively enlarged joint-moment basis on fixed boundary cases."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _part in ("src", "experiments/v1", "experiments/v2", "experiments/v5"):
    sys.path.insert(0, str(ROOT / _part))

from audit_pilot import check_success  # noqa: E402
from diagnostic_boundary import normalize  # noqa: E402
from adaptive_joint import extract_adaptive_candidates  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402


def _pack_grid(candidate, degree: int) -> dict:
    """Place each term at its actual pair of distinct axis nodes."""
    def unique(values):
        distinct = []
        positions = []
        for value in values:
            match = next((i for i, old in enumerate(distinct)
                          if abs(float(value) - old) <= 1e-8), None)
            if match is None:
                match = len(distinct)
                distinct.append(float(value))
            positions.append(match)
        return distinct, positions

    b, p = unique(candidate.b)
    c, q = unique(candidate.c)
    if len(set(zip(p, q))) != candidate.rank:
        raise ValueError("Two recovered terms occupy the same grid cell")
    for nodes in (b, c):
        for value in [(-0.997 + 1.994 * i / (2 * degree + 2))
                      for i in range(2 * degree + 3)]:
            if len(nodes) == degree + 1:
                break
            if all(abs(value - used) > 1e-7 for used in nodes):
                nodes.append(value)
    terms = [{"p": int(pi), "q": int(qi), "b": b[pi], "c": c[qi],
              "weight": {"real": float(w), "imag": 0.0}}
             for pi, qi, w in zip(p, q, candidate.weights)]
    return {"grid_m": degree + 1, "grid_n": degree + 1,
            "b": b, "c": c, "terms_data": terms,
            "terms": len(terms), "gamma_support": [[pi, qi] for pi, qi in zip(p, q)]}


def main() -> None:
    cases = [
        ("cartesian_2x3_d12_r6", normalize(
            12, [1.1, -0.9, 0.8, -0.7, 1.3, 0.6],
            [(b, c) for b in (-0.5, 0.4) for c in (-0.6, 0.05, 0.7)])),
        ("generic_d12_r7", normalize(
            12, [1.0, -0.8, 0.9, -1.1, 0.7, 1.2, -0.6],
            [(-0.75, 0.45), (-0.52, -0.55), (-0.25, 0.1), (0.05, 0.75),
             (0.27, -0.7), (0.5, 0.32), (0.78, -0.18)])),
    ]
    rows = []
    for case_id, poly in cases:
        lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
        candidates, attempts = extract_adaptive_candidates(poly, lower_bound)
        result = {"case_id": case_id, "lower_bound": lower_bound,
                  "attempts": attempts, "candidate_count": len(candidates)}
        if candidates:
            chosen = candidates[0]
            packed = _pack_grid(chosen, poly.degree)
            source = {"case_id": case_id, "degree": poly.degree,
                      "ordinary_coefficients": list(poly.ordinary_vector())}
            result["basis_degree"] = chosen.basis_degree
            result["audit"] = check_success(source, packed)
            result["distinct_b"] = len({row["b"] for row in packed["terms_data"]})
            result["distinct_c"] = len({row["c"] for row in packed["terms_data"]})
        rows.append(result)
    output = ROOT / "results" / "v6_adaptive"
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostic.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps([{k: row.get(k) for k in
                       ("case_id", "lower_bound", "candidate_count", "basis_degree",
                        "distinct_b", "distinct_c", "audit")} for row in rows],
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
