"""Freeze an independent boundary cohort before running the v7 solver."""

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

INPUTS = ROOT / "data" / "v7" / "inputs"
MANIFEST = ROOT / "data" / "v7" / "manifest.json"
SEED = 20261019
DEGREES = (8, 10, 12)
GROUPS = ("cartesian_2x3", "cartesian_3x2", "projective_axes", "projective_mixed")
REPLICATES = 4


def _canonical(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parameters(rng: random.Random, group: str, replicate: int
                ) -> tuple[list[float], list[tuple[float, float, float]]]:
    if group == "cartesian_2x3":
        b = [-0.68 + rng.uniform(-0.04, 0.04), 0.57 + rng.uniform(-0.04, 0.04)]
        c = [-0.73 + rng.uniform(-0.03, 0.03),
             0.04 + rng.uniform(-0.03, 0.03),
             0.71 + rng.uniform(-0.03, 0.03)]
        factors = [(1.0, x, y) for x in b for y in c]
    elif group == "cartesian_3x2":
        b = [-0.72 + rng.uniform(-0.03, 0.03),
             0.02 + rng.uniform(-0.03, 0.03),
             0.69 + rng.uniform(-0.03, 0.03)]
        c = [-0.59 + rng.uniform(-0.04, 0.04), 0.63 + rng.uniform(-0.04, 0.04)]
        factors = [(1.0, x, y) for x in b for y in c]
    elif group == "projective_axes":
        factors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    elif group == "projective_mixed":
        factors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                   (1.0, 0.18 + rng.uniform(-0.04, 0.04),
                    -0.23 + rng.uniform(-0.04, 0.04))]
    else:
        raise ValueError(group)
    # Signs and magnitudes are chosen before any solver run; no rejection sampling.
    signs = [1, -1, 1, -1, 1, 1]
    weights = [signs[(j + replicate) % len(signs)] * rng.uniform(0.7, 1.3)
               for j in range(len(factors))]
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
                scale = math.sqrt(math.fsum(float(value) ** 2 for value in moments))
                poly = generate_waring_polynomial(
                    degree, [weight / scale for weight in weights], factors)
                lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
                rows.append({
                    "case_id": f"boundary_d{degree:02d}_{group}_i{replicate:02d}",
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
            path = INPUTS / f"{case_id}.json"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Frozen input changed: {path}")
        if len(manifest["input_sha256"]) != manifest["planned"]:
            raise RuntimeError("Manifest count mismatch")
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
        "cohort": "independent_boundary_v7", "seed": SEED,
        "degrees": list(DEGREES), "groups": list(GROUPS),
        "replicates_per_cell": REPLICATES, "planned": len(rows),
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
