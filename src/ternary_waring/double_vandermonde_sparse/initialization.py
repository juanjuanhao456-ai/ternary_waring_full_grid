"""Initial-node generation for the Double Vandermonde sparse route."""

from numbers import Integral

import numpy as np


def _validate_positive_integer(value: object, *, name: str) -> int:
    """Return a positive integer argument, rejecting booleans explicitly."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _random_distinct_nodes(
    rng: np.random.Generator, count: int, scale: float
) -> np.ndarray:
    """Draw ``count`` distinct real nodes from the scale-controlled interval."""
    nodes = rng.uniform(-scale, scale, size=count)
    while np.unique(nodes).size != count:
        duplicate_values, counts = np.unique(nodes, return_counts=True)
        for value in duplicate_values[counts > 1]:
            duplicate_indices = np.flatnonzero(nodes == value)
            nodes[duplicate_indices[1:]] = rng.uniform(
                -scale, scale, size=len(duplicate_indices) - 1
            )
    return nodes


def generate_initial_bc(
    m: int,
    n: int,
    n_starts: int = 8,
    seed: int | None = 2026,
    scale: float = 1.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate reproducible, non-repeated initial nodes for known ``m,n``.

    The first start is deterministic: evenly spaced values in
    ``[-scale, scale]`` (or ``[0]`` for a single node).  Each later start
    uses independent uniform random nodes from the same interval.  Distinct
    nodes are enforced separately within every returned ``b`` and ``c``
    vector; no assumptions are made about the target polynomial.
    """
    m = _validate_positive_integer(m, name="m")
    n = _validate_positive_integer(n, name="n")
    n_starts = _validate_positive_integer(n_starts, name="n_starts")
    if isinstance(scale, bool) or not np.isscalar(scale):
        raise TypeError("scale must be a positive finite scalar")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive finite scalar")

    def evenly_spaced(count: int) -> np.ndarray:
        if count == 1:
            return np.zeros(1, dtype=float)
        return np.linspace(-scale, scale, count, dtype=float)

    starts = [(evenly_spaced(m), evenly_spaced(n))]
    rng = np.random.default_rng(seed)
    for _ in range(1, n_starts):
        starts.append(
            (
                _random_distinct_nodes(rng, m, scale),
                _random_distinct_nodes(rng, n, scale),
            )
        )
    return starts
