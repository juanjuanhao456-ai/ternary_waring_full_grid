"""Generate and freeze a new, solver-blind full-grid benchmark."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA = ROOT / "data" / "v1"
INPUTS = DATA / "inputs"
sys.path.insert(0, str(SRC))

from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

DEGREES = (4, 6, 8, 10, 12)
TERMS = (2, 3, 4)
REPLICATES = {"generic": 16, "near_pair": 4, "weight_imbalance": 4}
MASTER_SEED = "fresh-full-grid-independent-v1-20261019"
NODE_RANGE = 0.85
MIN_GENERIC_DISTANCE = 0.32
MIN_COORDINATE_DISTANCE = 0.06
TOLERANCE_RANK = 1e-10


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_digest() -> str:
    result = hashlib.sha256()
    for path in sorted(SRC.rglob("*.py")):
        result.update(path.relative_to(SRC).as_posix().encode("utf-8"))
        result.update(b"\0")
        result.update(path.read_bytes())
        result.update(b"\0")
    return result.hexdigest()


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def derived_seed(degree: int, terms: int, group: str, replicate: int) -> int:
    key = f"{MASTER_SEED}|{degree}|{terms}|{group}|{replicate}"
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")


def pair_distances(nodes: np.ndarray) -> np.ndarray:
    differences = nodes[:, None, :] - nodes[None, :, :]
    return np.linalg.norm(differences, axis=2)


def generic_nodes(rng: np.random.Generator, count: int) -> np.ndarray:
    for _ in range(20000):
        nodes = rng.uniform(-NODE_RANGE, NODE_RANGE, size=(count, 2))
        distances = pair_distances(nodes)
        off_diagonal = np.triu_indices(count, 1)
        if (np.min(distances[off_diagonal]) >= MIN_GENERIC_DISTANCE and
                np.min(np.abs(nodes[:, None, 0] - nodes[None, :, 0])[off_diagonal])
                >= MIN_COORDINATE_DISTANCE and
                np.min(np.abs(nodes[:, None, 1] - nodes[None, :, 1])[off_diagonal])
                >= MIN_COORDINATE_DISTANCE):
            return nodes
    raise RuntimeError("Could not sample separated independent nodes")


def make_nodes(rng: np.random.Generator, terms: int,
               group: str) -> tuple[np.ndarray, float | None]:
    if group != "near_pair":
        return generic_nodes(rng, terms), None
    for _ in range(20000):
        nodes = generic_nodes(rng, terms)
        distance = float(np.exp(rng.uniform(math.log(0.02), math.log(0.08))))
        angle = rng.uniform(0.0, 2.0 * math.pi)
        nodes[1] = nodes[0] + distance * np.array([math.cos(angle), math.sin(angle)])
        if np.max(np.abs(nodes[1])) > NODE_RANGE:
            continue
        if terms > 2 and np.min(pair_distances(nodes)[1, 2:]) < MIN_GENERIC_DISTANCE:
            continue
        if abs(nodes[1, 0] - nodes[0, 0]) < 1e-6 or abs(nodes[1, 1] - nodes[0, 1]) < 1e-6:
            continue
        return nodes, distance
    raise RuntimeError("Could not sample near-pair nodes")


def generate_case(degree: int, terms: int, group: str, replicate: int) -> dict:
    seed = derived_seed(degree, terms, group, replicate)
    rng = np.random.default_rng(seed)
    nodes, near_distance = make_nodes(rng, terms, group)
    raw_weights = rng.choice(np.array([-1.0, 1.0]), size=terms) * rng.uniform(
        0.7, 1.3, size=terms)
    weak_ratio = None
    if group == "weight_imbalance":
        weak_ratio = float(10.0 ** rng.uniform(-3.0, -1.0))
        raw_weights[-1] *= weak_ratio
    factors = [(1.0, float(b), float(c)) for b, c in nodes]
    raw_poly = generate_waring_polynomial(degree, raw_weights.tolist(), factors)
    raw_moments, _ = polynomial_to_moment_vector(raw_poly)
    scale = float(np.linalg.norm(raw_moments))
    if not math.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("Invalid moment norm")
    weights = raw_weights / scale
    poly = generate_waring_polynomial(degree, weights.tolist(), factors)
    moments, _ = polynomial_to_moment_vector(poly)
    moment_norm = float(np.linalg.norm(moments))
    if abs(moment_norm - 1.0) > 1e-10:
        raise RuntimeError("Moment normalization failed")
    lower_bound, ranks = catalecticant_rank_lower_bound(
        poly, rtol=TOLERANCE_RANK, atol=0.0)
    case_id = f"fresh_d{degree:02d}_r{terms}_{group}_i{replicate:02d}"
    return {
        "case_id": case_id, "degree": degree, "planted_terms": terms,
        "group": group, "replicate": replicate, "case_seed": seed,
        "ordinary_coefficients": [float(value) for value in poly.ordinary_vector()],
        "numerical_rank_lower_bound": int(lower_bound),
        "catalecticant_ranks_by_split": {str(k): int(v) for k, v in ranks.items()},
        "moment_norm": moment_norm,
        "construction": {
            "affine_nodes": [[float(b), float(c)] for b, c in nodes],
            "normalized_weights": [float(value) for value in weights],
            "raw_weights": [float(value) for value in raw_weights],
            "raw_moment_norm": scale, "near_distance": near_distance,
            "weak_ratio": weak_ratio,
        },
    }


def specifications() -> list[tuple[int, int, str, int]]:
    return [(degree, terms, group, replicate)
            for degree in DEGREES for terms in TERMS
            for group, count in REPLICATES.items() for replicate in range(count)]


def verify_frozen() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    expected_specs = specifications()
    if manifest["case_count"] != len(expected_specs) or len(manifest["case_ids"]) != len(expected_specs):
        raise RuntimeError("Unexpected manifest size")
    if manifest["generator_sha256"] != digest(Path(__file__).read_bytes()):
        raise RuntimeError("Generator source changed")
    if manifest["source_sha256"] != source_digest():
        raise RuntimeError("Solver source changed")
    for case_id in manifest["case_ids"]:
        path = INPUTS / f"{case_id}.json"
        if digest(path.read_bytes()) != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    print(json.dumps({"verified": True, "cases": len(manifest["case_ids"]),
                      "pilot": len(manifest["pilot_ids"]),
                      "by_degree": manifest["by_degree"],
                      "by_group": manifest["by_group"]}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_frozen()
        return
    if (DATA / "manifest.json").exists() or any(INPUTS.glob("*.json")):
        raise RuntimeError("Data already frozen; run --verify-only")
    specs = specifications()
    cases = [generate_case(*spec) for spec in specs]
    pilot_ids = [row["case_id"] for row in cases
                 if row["degree"] in (4, 8, 12) and row["replicate"] == 0]
    manifest = {
        "schema_version": 1, "master_seed": MASTER_SEED,
        "degrees": list(DEGREES), "planted_terms": list(TERMS),
        "replicates_by_group": REPLICATES, "case_count": len(cases),
        "case_ids": [row["case_id"] for row in cases], "pilot_ids": pilot_ids,
        "by_degree": dict(Counter(row["degree"] for row in cases)),
        "by_group": dict(Counter(row["group"] for row in cases)),
        "rank_lower_equals_planted": sum(
            row["numerical_rank_lower_bound"] == row["planted_terms"] for row in cases),
        "input_sha256": {row["case_id"]: digest(json_bytes(row)) for row in cases},
        "source_sha256": source_digest(),
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "grid_rule": "m=n=d+1", "solver_blind_to_construction": True,
        "rank_rtol": TOLERANCE_RANK,
    }
    INPUTS.mkdir(parents=True, exist_ok=True)
    for row in cases:
        (INPUTS / f"{row['case_id']}.json").write_bytes(json_bytes(row))
    (DATA / "manifest.json").write_bytes(json_bytes(manifest))
    verify_frozen()


if __name__ == "__main__":
    main()
