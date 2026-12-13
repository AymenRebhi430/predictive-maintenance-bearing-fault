"""Cost-based alarm threshold selection."""
from __future__ import annotations

import numpy as np


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp)."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    return tn, fp, fn, tp


def rates(y_true, y_pred) -> dict[str, float]:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    return {
        "catch_rate": tp / (tp + fn) if tp + fn else float("nan"),
        "false_alarm_rate": fp / (fp + tn) if fp + tn else float("nan"),
    }


def expected_cost(y_true, proba, threshold: float, c_miss: float, c_false_alarm: float) -> float:
    _, fp, fn, _ = confusion_counts(y_true, np.asarray(proba) >= threshold)
    return fn * c_miss + fp * c_false_alarm


def choose_threshold(y_true, proba, c_miss: float, c_false_alarm: float,
                     grid: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Pick the threshold with the lowest total cost.

    When several thresholds tie, the middle of the cheapest plateau is used, which is more
    robust than the edge of it. Returns (threshold, grid, cost_per_threshold).
    """
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    costs = np.array([expected_cost(y_true, proba, t, c_miss, c_false_alarm) for t in grid])
    best = np.flatnonzero(costs <= costs.min() + 1e-9)
    return float(grid[best[len(best) // 2]]), grid, costs
