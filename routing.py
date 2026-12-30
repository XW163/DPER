"""Kernel bounds and budget-constrained traversal, equations 3 through 5 and 9 through 12."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import expit, logit

from tree import BallTree


@dataclass(frozen=True)
class Calibration:
    slope: float = 1.0
    bias: float = 0.0

    def __post_init__(self):
        if self.slope <= 0 or not np.isfinite([self.slope, self.bias]).all():
            raise ValueError("Calibration needs a finite positive slope and finite intercept.")

    def apply(self, p):
        p = np.asarray(p, dtype=np.float64)
        return expit(self.slope * logit(p) + self.bias)


@dataclass
class Prediction:
    low: np.ndarray
    high: np.ndarray
    visits: np.ndarray
    triggered: np.ndarray
    threshold: float
    nodes: np.ndarray | None = None
    parents: np.ndarray | None = None

    @property
    def score(self):
        return 0.5 * (self.low + self.high)

    @property
    def decision(self):
        """Encode the unresolved state as -1."""
        return np.where(self.low >= self.threshold, 1, np.where(self.high < self.threshold, 0, -1))


@njit(cache=True)
def _calibrate(p, slope, bias):
    if p <= 0.0 or p >= 1.0:
        return p
    t = slope * (math.log(p) - math.log1p(-p)) + bias
    if t < 0:
        e = math.exp(t)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(-t))


@njit(cache=True)
def _bounds(lower, upper, prior, slope, bias):
    a = prior * lower[1]
    b = prior * upper[1]
    lo = a / (a + (1.0 - prior) * upper[0])
    hi = b / (b + (1.0 - prior) * lower[0])
    return _calibrate(lo, slope, bias), _calibrate(hi, slope, bias)


@njit(cache=True)
def _contribution(q, mu, radius, weight, factor):
    d2 = 0.0
    for k in range(len(q)):
        d2 += (q[k] - mu[k]) ** 2
    d = math.sqrt(d2)
    return (
        weight * math.exp(-factor * (d + radius) ** 2),
        weight * math.exp(-factor * max(0.0, d - radius) ** 2),
    )


@njit(cache=True)
def _walk(
    points,
    centers,
    radius,
    weight,
    left,
    prior,
    bandwidth,
    light,
    total,
    threshold,
    width,
    slope,
    bias,
    record,
    mode,
):
    """Maintain two priority queues and propagate replacement sums up the visited path."""
    n = len(points)
    out = np.empty((n, 4))
    trace = np.empty((n if record else 0, total), dtype=np.int64)
    route = np.empty((n if record else 0, total // 2 - 1), dtype=np.int64)
    factor = 0.5 / (bandwidth * bandwidth)
    lo, hi = np.empty(total), np.empty(total)
    up, down = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
    lower, upper = np.empty(2), np.empty(2)
    for i in range(n):
        q = points[i]
        # The opposing evidence is constant within each class when priorities are compared.
        queues = [[(0.0, 0, 0)], [(0.0, 0, 0)]]
        for c in range(2):
            queues[c].pop()
            lo[c], hi[c] = _contribution(q, centers[c], radius[c], weight[c], factor)
            lower[c], upper[c] = lo[c], hi[c]
            up[c] = -1
            if left[c] >= 0:
                heapq.heappush(queues[c], (lo[c] - hi[c], c, c))
            if record:
                trace[i, c] = c
        used = 2
        triggered = False
        checkpoint = light
        while True:
            if used == checkpoint:
                a, b = _bounds(lower, upper, prior, slope, bias)
                needs_more = (a < threshold <= b) or (b - a > width)
                if used == light:
                    triggered = needs_more and total > light
                if used == total or not needs_more:
                    break
                if mode == 1:
                    checkpoint = used + 2
                elif mode == 2:
                    checkpoint = min(2 * used, total)
                else:
                    checkpoint = total
            if not queues[0] and not queues[1]:
                break
            # The common access increment of two cancels in the argmax.
            p0 = -queues[0][0][0] * upper[1] if queues[0] else -1.0
            p1 = -queues[1][0][0] * upper[0] if queues[1] else -1.0
            c = int(p1 > p0)
            _, node, pos = heapq.heappop(queues[c])
            down[pos] = used
            if record:
                route[i, used // 2 - 1] = pos
            for offset in range(2):
                child = left[node] + offset
                j = used + offset
                up[j] = pos
                lo[j], hi[j] = _contribution(
                    q, centers[child], radius[child], weight[child], factor
                )
                if left[child] >= 0:
                    heapq.heappush(queues[c], (lo[j] - hi[j], child, j))
                if record:
                    trace[i, j] = child
            # Positive pairwise sums avoid cancellation when a broad parent disappears.
            while pos >= 0:
                j = down[pos]
                lo[pos], hi[pos] = lo[j] + lo[j + 1], hi[j] + hi[j + 1]
                pos = up[pos]
            new_l = max(lower[c], lo[c])
            new_u = min(upper[c], hi[c])
            if new_l <= new_u and math.isfinite(new_l + new_u):
                lower[c], upper[c] = new_l, new_u
            used += 2
        a, b = _bounds(lower, upper, prior, slope, bias)
        out[i, 0], out[i, 1] = a, b
        out[i, 2], out[i, 3] = used, 1.0 if triggered else 0.0
    return out, trace, route


def predict(
    tree: BallTree,
    queries,
    prior: float,
    bandwidth: float,
    light: int,
    total: int,
    threshold: float,
    width: float,
    calibration: Calibration = Calibration(),
    *,
    record: bool = False,
    stopping: str = "cap",
) -> Prediction:
    """Count both class roots and every visited child. A full traversal costs 2N - 2."""
    x = np.ascontiguousarray(queries, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != tree.center.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid query embeddings.")
    if not (0 < prior < 1 and 0 < bandwidth < np.inf and 0 <= width <= 1):
        raise ValueError("Invalid kernel or decision parameters.")
    if not 0 <= threshold <= np.nextafter(1.0, 2.0):
        raise ValueError("Invalid threshold.")
    if not (2 <= light <= total and not light % 2 and not total % 2):
        raise ValueError("Budgets must be ordered even integers, starting at two.")
    if record and light != total:
        raise ValueError("Training traces use a single fixed budget.")
    mode = ("cap", "split", "budget").index(stopping)
    light, total = min(light, len(tree.left)), min(total, len(tree.left))
    out, visited, parents = _walk(
        x,
        tree.center,
        tree.radius,
        tree.weight,
        tree.left,
        prior,
        bandwidth,
        light,
        total,
        threshold,
        width,
        calibration.slope,
        calibration.bias,
        record,
        mode,
    )
    if not np.isfinite(out).all() or (out[:, 0] > out[:, 1]).any():
        raise FloatingPointError("Invalid score bounds.")
    return Prediction(
        out[:, 0],
        out[:, 1],
        out[:, 2].astype(np.int64),
        out[:, 3].astype(bool),
        threshold,
        visited if record else None,
        parents if record else None,
    )
