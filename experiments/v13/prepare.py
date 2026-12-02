"""Freeze independent near-grid and control cases before v13 comparison."""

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

INPUTS = ROOT / "data" / "v13" / "inputs"
MANIFEST = ROOT / "data" / "v13" / "manifest.json"
SEED = 20261021
DEGREES = (8, 10, 12)
GROUPS = ("pseudo_2x3", "pseudo_3x2", "true_2x3", "generic_r6")
REPLICATES = 8
GAPS = (1e-4, 2e-4, 4e-4, 8e-4)
DISPLACEMENTS = (0.002, 0.006)


def _canonical(row: dict) -> bytes:
    return (json.dumps(row, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parameters(rng: random.Random, group: str, replicate: int):
    gap = GAPS[replicate % len(GAPS)]
    displacement = DISPLACEMENTS[replicate // len(GAPS)]
    if group in ("pseudo_2x3", "true_2x3"):
        first_b = -0.38 + rng.uniform(-0.02, 0.02)
        b = (first_b, first_b + gap)
        c = tuple(value + rng.uniform(-0.02, 0.02)
                  for value in (-0.69, 0.04, 0.72))
        factors = [(1.0, x, y) for x in b for y in c]
        if group == "pseudo_2x3":
            x, y = factors[-1][1:]
            factors[-1] = (1.0, x, y + displacement)
    elif group == "pseudo_3x2":
        first_c = -0.34 + rng.uniform(-0.02, 0.02)
        c = (first_c, first_c + gap)
        b = tuple(value + rng.uniform(-0.02, 0.02)
                  for value in (-0.70, 0.03, 0.73))
        factors = [(1.0, x, y) for x in b for y in c]
        x, y = factors[-1][1:]
        factors[-1] = (1.0, x + displacement, y)
    else:
        base = ((-0.77, 0.48), (-0.52, -0.51), (-0.20, 0.14),
                (0.10, 0.70), (0.45, -0.39), (0.78, 0.20))
        factors = [(1.0, b + rng.uniform(-0.03, 0.03),
                    c + rng.uniform(-0.03, 0.03)) for b, c in base]
    signs = (1, -1, 1, -1, 1, 1)
    weights = [signs[(index + replicate) % 6] * rng.uniform(0.7, 1.3)
               for index in range(6)]
    return weights, factors


def _rows() -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for degree in DEGREES:
        for group in GROUPS:
            for replicate in range(REPLICATES):
                weights, factors = _parameters(rng, group, replicate)
                raw = generate_waring_polynomial(degree, weights, factors)
                moments, _ = polynomial_to_moment_vector(raw)
                norm = math.sqrt(math.fsum(float(v) ** 2 for v in moments))
                poly = generate_waring_polynomial(
                    degree, [w / norm for w in weights], factors)
                lower, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
                rows.append({
                    "case_id": f"near_d{degree:02d}_{group}_i{replicate:02d}",
                    "degree": degree, "group": group,
                    "construction_terms": 6,
                    "numerical_rank_lower_bound": lower,
                    "ordinary_coefficients": [float(v)
                                              for v in poly.ordinary_vector()],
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
        data = _canonical(row)
        (INPUTS / f"{row['case_id']}.json").write_bytes(data)
        digests[row["case_id"]] = hashlib.sha256(data).hexdigest()
    manifest = {
        "cohort": "near_nonshared_holdout_v13", "seed": SEED,
        "degrees": list(DEGREES), "groups": list(GROUPS),
        "replicates_per_cell": REPLICATES, "planned": len(rows),
        "gaps": list(GAPS), "displacements": list(DISPLACEMENTS),
        "rank_lower_equals_construction": sum(
            row["numerical_rank_lower_bound"] == 6 for row in rows),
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
