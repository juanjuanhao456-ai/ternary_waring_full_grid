"""Freeze a broad, solver-blind structural cohort before comparing v7 and v10."""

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

INPUTS = ROOT / "data" / "v12" / "inputs"
MANIFEST = ROOT / "data" / "v12" / "manifest.json"
SEED = 20261020
DEGREES = (8, 10, 12)
GROUPS = ("generic_r4", "generic_r6", "l_shape_r3", "incomplete_grid_r5",
          "shared_b_r6", "shared_c_r6", "pseudo_grid_r6", "rotated_r6")
REPLICATES = 4
GENERIC_BASE = ((-0.73, 0.42), (-0.48, -0.55), (-0.19, 0.11),
                (0.14, 0.68), (0.42, -0.36), (0.75, 0.24))


def _canonical(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _jitter(rng: random.Random, value: float, width: float = 0.025) -> float:
    return value + rng.uniform(-width, width)


def _parameters(rng: random.Random, group: str, replicate: int
                ) -> tuple[list[float], list[tuple[float, float, float]]]:
    if group in ("generic_r4", "generic_r6", "rotated_r6"):
        count = 4 if group == "generic_r4" else 6
        nodes = [(_jitter(rng, b), _jitter(rng, c))
                 for b, c in GENERIC_BASE[:count]]
        if group == "rotated_r6":
            a12, a13, a21, a23, a31, a32 = [rng.uniform(-0.35, 0.35)
                                               for _ in range(6)]
            factors = [(1 + a21 * b + a31 * c,
                        a12 + b + a32 * c,
                        a13 + a23 * b + c) for b, c in nodes]
        else:
            factors = [(1.0, b, c) for b, c in nodes]
    elif group == "l_shape_r3":
        b0, b1 = _jitter(rng, -0.43), _jitter(rng, 0.56)
        c0, c1 = _jitter(rng, -0.61), _jitter(rng, 0.47)
        factors = [(1.0, b0, c0), (1.0, b0, c1), (1.0, b1, c1)]
    elif group == "incomplete_grid_r5":
        b = [_jitter(rng, -0.53), _jitter(rng, 0.57)]
        c = [_jitter(rng, -0.67), _jitter(rng, 0.02), _jitter(rng, 0.71)]
        full = [(1.0, x, y) for x in b for y in c]
        factors = [node for index, node in enumerate(full)
                   if index != replicate % len(full)]
    elif group == "shared_b_r6":
        b = [_jitter(rng, value) for value in (-0.69, 0.01, 0.66)]
        c = [_jitter(rng, value) for value in
             (-0.77, -0.48, -0.22, 0.17, 0.43, 0.75)]
        factors = [(1.0, b[index // 2], c[index]) for index in range(6)]
    elif group == "shared_c_r6":
        b = [_jitter(rng, value) for value in
             (-0.78, -0.49, -0.16, 0.15, 0.47, 0.76)]
        c = [_jitter(rng, value) for value in (-0.65, 0.03, 0.69)]
        factors = [(1.0, b[index], c[index // 2]) for index in range(6)]
    elif group == "pseudo_grid_r6":
        first = _jitter(rng, -0.36, 0.01)
        gap = (1e-4, 1.5e-4, 2e-4, 3e-4)[replicate]
        c = (-0.68, 0.04, 0.72)
        factors = [(1.0, b, y) for b in (first, first + gap) for y in c]
        a, b, displaced_c = factors[-1]
        factors[-1] = (a, b, displaced_c + (0.002, 0.004, 0.008, 0.016)[replicate])
    else:
        raise ValueError(group)
    signs = (1, -1, 1, -1, 1, 1)
    weights = [signs[(index + replicate) % len(signs)] * rng.uniform(0.75, 1.25)
               for index in range(len(factors))]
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
                norm = math.sqrt(math.fsum(float(value) ** 2 for value in moments))
                poly = generate_waring_polynomial(
                    degree, [weight / norm for weight in weights], factors)
                lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
                rows.append({
                    "case_id": f"broad_d{degree:02d}_{group}_i{replicate:02d}",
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
        "cohort": "broad_structural_holdout_v12", "seed": SEED,
        "degrees": list(DEGREES), "groups": list(GROUPS),
        "replicates_per_cell": REPLICATES, "planned": len(rows),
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
