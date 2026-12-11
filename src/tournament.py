"""Evaluate practice budgets on fresh bouts and enumerate fixed-opponent histories."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
from itertools import product
import json
import math
from pathlib import Path
import random

import numpy as np

from .learning import TACTICS, belief, choose, expected_scores, minimax, mixture, payoff_table
from .policies import POLICIES
from .spleef_game import Config, play

METHODS = ("static", "adaptive", "recent")
BUDGETS = (0, 1, 3, 5)
DEFAULT_C = 2.0
DEFAULT_TAU = 0.2


@dataclass(frozen=True)
class Bout:
    tactics: tuple[int, int]
    seed: int
    row_side: int
    probabilities: tuple[np.ndarray, np.ndarray]
    observations: tuple[tuple[int, ...], tuple[int, ...]]


def series(matrix, baselines, modes, fixed, budget, seed, c=DEFAULT_C, tau=DEFAULT_TAU):
    """Yield B practice bouts and one final bout, updating after each practice."""
    rng = random.Random(seed)
    # Draw final randomness first so it is paired across methods and budgets.
    final_randomness = (rng.random(), rng.random(), rng.getrandbits(63), rng.randrange(2))
    observations: tuple[list[int], list[int]] = ([], [])
    for turn in range(budget + 1):
        randomness = final_randomness if turn == budget else (
            rng.random(), rng.random(), rng.getrandbits(63), rng.randrange(2))
        roll_row, roll_col, game_seed, row_side = randomness
        p, q = tuple(fixed[role] if modes[role] == "fixed" else
                     mixture(matrix, baselines, role, modes[role], observations[role], c, tau)
                     for role in (0, 1))
        tactics = (choose(p, roll_row), choose(q, roll_col))
        yield Bout(tactics, game_seed, row_side, (p, q), tuple(tuple(o) for o in observations))
        if turn < budget:
            observations[0].append(tactics[1])
            observations[1].append(tactics[0])


def evaluate_history(calibration, holdout, baselines, opponent, role, method, budget, c, tau):
    """Use the evaluator's known opponent mixture to integrate every history."""
    true_scores = expected_scores(holdout, role, opponent)
    static_score = float(baselines[role] @ true_scores)
    expected_score = 0.0
    chance_worse = 0.0
    for history in product(range(len(opponent)), repeat=budget):
        probability = math.prod(opponent[index] for index in history)
        p = mixture(calibration, baselines, role, method, history, c, tau)
        score = float(p @ true_scores)
        expected_score += probability * score
        if score < static_score - 1e-12:
            chance_worse += probability
    return expected_score, float(max(true_scores) - expected_score), chance_worse


def opponents():
    for strength, favored in (("mild", 0.45), ("strong", 0.70)):
        for index, name in enumerate(TACTICS):
            probabilities = np.full(len(TACTICS), (1 - favored) / (len(TACTICS) - 1))
            probabilities[index] = favored
            yield f"{strength}_{name}", probabilities


def interval(samples, low, high):
    samples = np.asarray(samples, dtype=float)
    center = float(np.mean(samples))
    radius = float(1.96 * samples.std(ddof=1) / math.sqrt(len(samples)))
    return [max(low, center - radius), min(high, center + radius)]


def wilson(wins, n):
    p = wins / n
    z2 = 1.96 ** 2
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = 1.96 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def run(calibration_path: Path, holdout_path: Path, output: Path, n: int, seed: int):
    if n < 2 or n % 2:
        raise ValueError("trial count must be even and at least two")
    calibration_config = json.loads(calibration_path.read_text(encoding="utf-8"))["config"]
    holdout_config = json.loads(holdout_path.read_text(encoding="utf-8"))["config"]
    if calibration_config != holdout_config:
        raise ValueError("payoff files must describe the same arena")
    config = Config(**calibration_config)
    calibration, holdout = payoff_table(calibration_path), payoff_table(holdout_path)
    p, q, value = minimax(calibration)
    baselines = p, q
    output.mkdir(parents=True, exist_ok=True)
    rows, examples = [], []
    scores_by_bout: dict[tuple, int] = {}

    def row_score(bout: Bout) -> int:
        key = (bout.seed, bout.row_side, bout.tactics)
        if key not in scores_by_bout:
            left, right = [POLICIES[tactic] for tactic in bout.tactics]
            if bout.row_side == 1:
                left, right = right, left
            scores_by_bout[key] = play(left, right, bout.seed, config)["score_left"] * (1 - 2 * bout.row_side)
        return scores_by_bout[key]

    def save_example(name, method, role, bouts, c):
        examples.append({"condition": name, "method": method, "role": role,
            "bouts": [{"tactics": [TACTICS[t] for t in b.tactics], "seed": b.seed,
                       "row_side": b.row_side, "score_row": row_score(b),
                       "mixtures": [p.tolist() for p in b.probabilities],
                       "learner_belief": belief(baselines[1 - role], b.observations[role], c).tolist()}
                      for b in bouts]})

    with gzip.open(output / "trials.csv.gz", "wt", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "method", "budget", "c", "tau", "trial", "trial_seed",
                         "role", "row_side", "row_tactic", "column_tactic", "bout_seed", "score"])

        def measure(name, opponent, method, budget, c, tau, static_scores=None):
            scores = []
            mutual = opponent is None
            for trial in range(n):
                role = 0 if mutual else trial % 2
                if mutual:
                    modes, fixed = (method, method), (None, None)
                else:
                    modes, fixed = ["fixed", "fixed"], [opponent, opponent]
                    modes[role] = method
                bouts = list(series(calibration, baselines, modes, fixed, budget, seed + trial, c, tau))
                final = bouts[-1]
                score = row_score(final) * (1 - 2 * role)
                scores.append(score)
                writer.writerow([name, method, budget, c, tau, trial, seed + trial, role, final.row_side,
                                 TACTICS[final.tactics[0]], TACTICS[final.tactics[1]], final.seed, score])
                if trial == 0 and budget == 5 and method == "adaptive":
                    save_example(name, method, role, bouts, c)
            differences = np.array(scores) - np.array(static_scores) if static_scores is not None else None
            w, d, l = (scores.count(score) for score in (1, 0, -1))
            result = {"condition": name, "method": method, "budget": budget, "c": c, "tau": tau,
                      "n": n, "wins": w, "draws": d, "losses": l, "mean": (w - l) / n,
                      "score_ci95": interval(scores, -1, 1), "win_rate": w / n, "win_ci95": wilson(w, n)}
            if differences is not None:
                result.update(paired_gain=float(differences.mean()), paired_gain_ci95=interval(differences, -2, 2))
            if not mutual:
                exact = [evaluate_history(calibration, holdout, baselines, opponent, r, method, budget, c, tau)
                         for r in (0, 1)]
                result.update(zip(("exact_score", "exact_regret", "chance_worse_than_static"),
                                  (float(x) for x in np.mean(exact, axis=0))))
            rows.append(result)
            return scores

        for name, opponent in opponents():
            print(f"Scoring {name}", flush=True)
            for budget in BUDGETS:
                static = measure(name, opponent, "static", budget, DEFAULT_C, DEFAULT_TAU)
                for method in ("adaptive", "recent"):
                    measured = measure(name, opponent, method, budget, DEFAULT_C, DEFAULT_TAU, static)
                    if budget == 0 and measured != static:
                        raise RuntimeError("methods must agree bout for bout at budget zero")
                if name.startswith("strong_") and budget == 3:
                    for c, tau in ((0.5, 0.2), (5, 0.2), (2, 0.1), (2, 0.5)):
                        measure(name, opponent, "adaptive", budget, c, tau, static)
        print("Scoring mutual adaptation", flush=True)
        for budget in BUDGETS:
            static = measure("mutual", None, "static", budget, DEFAULT_C, DEFAULT_TAU)
            measure("mutual", None, "adaptive", budget, DEFAULT_C, DEFAULT_TAU, static)

    result = {"seed": seed, "trials_per_condition": n, "config": vars(config), "tactics": TACTICS,
              "calibration": calibration.tolist(), "holdout": holdout.tolist(),
              "baseline_row": p.tolist(), "baseline_column": q.tolist(), "calibration_value": value,
              "opponents": {name: probs.tolist() for name, probs in opponents()}, "rows": rows}
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "trajectories.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path("results/calibration/matchups.json"))
    parser.add_argument("--holdout", type=Path, default=Path("results/holdout/matchups.json"))
    parser.add_argument("--output", type=Path, default=Path("results/tournament"))
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=730000)
    args = parser.parse_args()
    result = run(args.calibration, args.holdout, args.output, args.trials, args.seed)
    print(f"Wrote {len(result['rows'])} conditions to {args.output}")
