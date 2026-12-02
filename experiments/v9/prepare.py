"""Freeze an extreme-scale numerical boundary cohort without rejection sampling."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

INPUTS = ROOT / "data" / "v9" / "inputs"
MANIFEST = ROOT / "data" / "v9" / "manifest.json"
SEED = 20261028
DEGREES = (8, 12)
GROUPS = ("tiny_gap_2x3", "tiny_gap_3x2", "tiny_chart_r4", "tiny_chart_r6")
SCALES = (1e-2, 1e-3, 1e-4, 1e-5)


def _canonical(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parameters(rng: random.Random, group: str, replicate: int
                ) -> tuple[list[float], list[tuple[float, float, float]]]:
    scale = SCALES[replicate]
    if group == "tiny_gap_2x3":
        first = -0.35 + rng.uniform(-0.02, 0.02)
        factors = [(1.0, b, c) for b in (first, first + scale)
                   for c in (-0.72, 0.03, 0.68)]
    elif group == "tiny_gap_3x2":
        first = -0.38 + rng.uniform(-0.02, 0.02)
        factors = [(1.0, b, c) for b in (-0.71, -0.04, 0.64)
                   for c in (first, first + scale)]
    elif group in ("tiny_chart_r4", "tiny_chart_r6"):
        base = [(-0.64, 0.17), (-0.22, -0.61), (0.41, 0.10),
                (0.73, -0.36), (-0.48, 0.68), (0.16, 0.55)]
        rank = 4 if group.endswith("r4") else 6
        shifted = [(b + rng.uniform(-0.035, 0.035),
                    c + rng.uniform(-0.035, 0.035)) for b, c in base[:rank]]
        b0, c0 = shifted[0]
        v = 0.22
        u = (scale - 1.0 - v * c0) / b0
        factors = [(1.0 + u * b + v * c,
                    0.31 + b - 0.17 * c,
                    -0.24 + 0.19 * b + c) for b, c in shifted]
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
                    "case_id": f"extreme_d{degree:02d}_{group}_i{replicate:02d}",
                    "degree": degree, "group": group,
                    "scale_parameter": SCALES[replicate],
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
        "cohort": "extreme_numerical_boundary_v9", "seed": SEED,
        "degrees": list(DEGREES), "groups": list(GROUPS),
        "scales": list(SCALES), "planned": len(rows),
        "rank_lower_equals_construction": sum(
            row["numerical_rank_lower_bound"] == row["construction_terms"]
            for row in rows),
        "rank_lower_by_group": {
            group: dict(Counter(row["numerical_rank_lower_bound"]
                                for row in rows if row["group"] == group))
            for group in GROUPS},
        "input_sha256": digests,
    }
    MANIFEST.write_bytes(_canonical(manifest))
    print(json.dumps({"frozen": len(rows),
                      "rank_lower_equals_construction":
                      manifest["rank_lower_equals_construction"],
                      "rank_lower_by_group": manifest["rank_lower_by_group"]}))


if __name__ == "__main__":
    main()
