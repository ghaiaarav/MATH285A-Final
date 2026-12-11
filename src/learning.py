"""Three ways of choosing tactics from an estimated zero-sum payoff table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from .policies import POLICIES

TACTICS = tuple(policy.id for policy in POLICIES)


def payoff_table(path: Path) -> np.ndarray:
    results = json.loads(path.read_text(encoding="utf-8"))
    scores = {(r["row"], r["column"]): (r["wins"] - r["losses"]) / r["n"] for r in results["rows"]}
    return np.array([[scores[row, col] for col in TACTICS] for row in TACTICS])


def minimax(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    rows, cols = matrix.shape
    row = linprog([0] * rows + [-1], A_ub=np.column_stack((-matrix.T, np.ones(cols))),
                  b_ub=np.zeros(cols), A_eq=[[1] * rows + [0]], b_eq=[1],
                  bounds=[(0, 1)] * rows + [(None, None)], method="highs")
    col = linprog([0] * cols + [1], A_ub=np.column_stack((matrix, -np.ones(rows))),
                  b_ub=np.zeros(rows), A_eq=[[1] * cols + [0]], b_eq=[1],
                  bounds=[(0, 1)] * cols + [(None, None)], method="highs")
    if not row.success or not col.success:
        raise ValueError("could not solve both minimax programs")
    p, q = row.x[:-1], col.x[:-1]
    lower, upper = min(p @ matrix), max(matrix @ q)
    if not np.isclose(lower, upper, atol=1e-8):
        raise ValueError(f"minimax strategies disagree: lower={lower}, upper={upper}")
    return p, q, float((lower + upper) / 2)


def belief(prior: np.ndarray, observations: Sequence[int], c: float) -> np.ndarray:
    if c <= 0:
        raise ValueError("prior strength must be positive")
    counts = np.bincount(observations, minlength=len(prior)) if observations else np.zeros(len(prior))
    return (c * prior + counts) / (c + len(observations))


def expected_scores(matrix: np.ndarray, role: int, opponent: np.ndarray) -> np.ndarray:
    return matrix @ opponent if role == 0 else -matrix.T @ opponent


def softmax(scores: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        raise ValueError("temperature must be positive")
    weights = np.exp((scores - max(scores)) / tau)
    return weights / weights.sum()


def mixture(matrix: np.ndarray, baselines: tuple[np.ndarray, np.ndarray], role: int, mode: str,
            observations: Sequence[int], c: float, tau: float) -> np.ndarray:
    if mode == "static" or not observations:
        return baselines[role]
    if mode == "adaptive":
        return softmax(expected_scores(matrix, role, belief(baselines[1 - role], observations, c)), tau)
    if mode == "recent":
        opponent = np.eye(len(baselines[1 - role]))[observations[-1]]
        scores = expected_scores(matrix, role, opponent)
        best = np.isclose(scores, max(scores), atol=1e-12, rtol=0)
        return best / best.sum()
    raise ValueError(f"unknown method {mode!r}")


def choose(distribution: np.ndarray, roll: float) -> int:
    return min(int(np.searchsorted(np.cumsum(distribution), roll, side="right")), len(distribution) - 1)
