"""Freeze harder near-collision and general-linear-chart samples before solving."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

INPUTS = ROOT / "data" / "v8" / "inputs"
MANIFEST = ROOT / "data" / "v8" / "manifest.json"
SEED = 20261027
DEGREES = (8, 10, 12)
GROUPS = ("close_2x3", "close_3x2", "linear_chart_r4", "linear_chart_r6")
GAPS = (0.15, 0.10, 0.07, 0.05)
CHART_OFFSETS = (0.02, 0.05, 0.10, 0.20)


def _canonical(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parameters(rng: random.Random, group: str, replicate: int
                ) -> tuple[list[float], list[tuple[float, float, float]]]:
    if group == "close_2x3":
        first = -0.35 + rng.uniform(-0.02, 0.02)
        b = (first, first + GAPS[replicate])
        c = (-0.72, 0.03, 0.68)
        factors = [(1.0, x, y) for x in b for y in c]
    elif group == "close_3x2":
        first = -0.38 + rng.uniform(-0.02, 0.02)
        b = (-0.71, -0.04, 0.64)
        c = (first, first + GAPS[replicate])
        factors = [(1.0, x, y) for x in b for y in c]
    elif group in ("linear_chart_r4", "linear_chart_r6"):
        base = [(-0.64, 0.17), (-0.22, -0.61), (0.41, 0.10),
                (0.73, -0.36), (-0.48, 0.68), (0.16, 0.55)]
        rank = 4 if group.endswith("r4") else 6
        shifted = [(b + rng.uniform(-0.035, 0.035),
                    c + rng.uniform(-0.035, 0.035)) for b, c in base[:rank]]
        # A single general invertible linear change makes the first term's
        # original x-coordinate near zero, independently of solver outcomes.
        b0, c0 = shifted[0]
        v = 0.22
        u = (CHART_OFFSETS[replicate] - 1.0 - v * c0) / b0
        factors = [(1.0 + u * b + v * c,
                    0.31 + b - 0.17 * c,
                    -0.24 + 0.19 * b + c) for b, c in shifted]
        determinant = ((1.0 + 0.17 * 0.19)
                       - 0.31 * (u - 0.19 * v)
                       - 0.24 * (-0.17 * u - v))
        if abs(determinant) < 0.15:
            raise RuntimeError("Preset linear change became nearly singular")
    else:
        raise ValueError(group)
    signs = (1, -1, 1, -1, 1, 1)
    weights = [signs[(j + replicate) % len(signs)] * rng.uniform(0.8, 1.2)
               for j in range(len(factors))]
    return weights, factors


def _rows() -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for degree in DEGREES:
        for group in GROUPS:
            for replicate in range(4):
                weights, factors = _parameters(rng, group, replicate)
                raw = generate_waring_polynomial(degree, weights, factors)
                moments, _ = polynomial_to_moment_vector(raw)
                scale = math.sqrt(math.fsum(float(value) ** 2 for value in moments))
                poly = generate_waring_polynomial(
                    degree, [weight / scale for weight in weights], factors)
                lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
                rows.append({
                    "case_id": f"stress_d{degree:02d}_{group}_i{replicate:02d}",
                    "degree": degree, "group": group,
                    "construction_terms": len(factors),
                    "numerical_rank_lower_bound": lower_bound,
                    "ordinary_coefficients": [float(value)
                                              for value in poly.ordinary_vector()],
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for case_id, digest in manifest["input_sha256"].items():
            if hashlib.sha256((INPUTS / f"{case_id}.json").read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Frozen input changed: {case_id}")
        print(json.dumps({"verified": manifest["planned"],
                          "rank_lower_equals_construction":
                          manifest["rank_lower_equals_construction"]}))
        return
    if MANIFEST.exists():
        raise RuntimeError("Cohort already frozen; use --verify-only")
    rows = _rows()
    INPUTS.mkdir(parents=True, exist_ok=False)
    digests = {}
    for row in rows:
        content = _canonical(row)
        (INPUTS / f"{row['case_id']}.json").write_bytes(content)
        digests[row["case_id"]] = hashlib.sha256(content).hexdigest()
    manifest = {
        "cohort": "independent_stress_v8", "seed": SEED,
        "degrees": list(DEGREES), "groups": list(GROUPS),
        "replicates_per_cell": 4, "planned": len(rows),
        "rank_lower_equals_construction": sum(
            row["numerical_rank_lower_bound"] == row["construction_terms"]
            for row in rows),
        "input_sha256": digests,
    }
    MANIFEST.write_bytes(_canonical(manifest))
    print(json.dumps({"frozen": len(rows),
                      "rank_lower_equals_construction":
                      manifest["rank_lower_equals_construction"]}))


if __name__ == "__main__":
    main()
