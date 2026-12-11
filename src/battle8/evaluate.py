"""Held-out evaluation, paired-replicate aggregation, and bootstrap uncertainty intervals."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import time
from typing import Any

import numpy as np

from .games.base import Game, Policy, play_match


def _eval_match_task(task: tuple[Game, Policy, Policy, int, int, Any, int, bool]) -> dict[str, Any]:
    game, learner_policy, opponent_policy, match_seed, side, opening, pair_idx, record_trajectories = task
    l_rng = np.random.default_rng(match_seed * 13 + side * 3 + 101)
    o_rng = np.random.default_rng(match_seed * 13 + side * 3 + 202)
    t0_wall = time.perf_counter()
    res = play_match(
        game=game,
        learner_policy=learner_policy,
        opponent_policy=opponent_policy,
        seed=match_seed,
        side=side,
        opening=opening,
        learner_rng=l_rng,
        opponent_rng=o_rng,
        record_events=record_trajectories,
    )
    res["elapsed_s"] = round(time.perf_counter() - t0_wall, 6)
    res["pair_idx"] = pair_idx
    return res


def evaluate_policy(
    game: Game,
    learner_policy: Policy,
    opponent_policy: Policy,
    eval_games: int,
    base_seed: int,
    record_trajectories: bool = False,
    executor: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a frozen learner policy on held-out seeds and openings with balanced sides."""
    eval_openings = game.opening_pool("eval")
    tasks = []
    for idx in range(eval_games):
        side = idx % 2
        pair_idx = idx // 2
        match_seed = int(base_seed) + pair_idx
        opening = eval_openings[pair_idx % len(eval_openings)] if eval_openings else None
        tasks.append((game, learner_policy, opponent_policy, match_seed, side, opening, pair_idx, record_trajectories))
    if executor is not None and len(tasks) >= 16:
        chunksize = max(1, len(tasks) // 24)
        return list(executor.map(_eval_match_task, tasks, chunksize=chunksize))
    return [_eval_match_task(task) for task in tasks]


def paired_bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[str, float, float]:
    """Compute bootstrap confidence interval across independent replicate means."""
    n = len(values)
    if n <= 1:
        val = float(values[0]) if n == 1 else 0.0
        return "single_replicate_point", val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(values[idx], axis=1)
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    label = "exploratory_bootstrap_95" if n < 5 else "replicate_bootstrap_95"
    return label, low, high


def aggregate_summary_rows(
    eval_match_rows: list[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    """Aggregate held-out evaluation rows by (game, condition, learner, phase) over independent replicates."""
    grouped: dict[tuple[str, str, str, int], dict[int, list[dict[str, Any]]]] = {}
    for row in eval_match_rows:
        if row["split"] != "eval":
            continue
        key = (row["game"], row["condition"], row["learner"], int(row["phase"]))
        rep = int(row["replicate"])
        grouped.setdefault(key, {}).setdefault(rep, []).append(row)

    # Phase 0 mean per (game, condition, learner) serves as baseline_score.
    phase0_means: dict[tuple[str, str, str], float] = {}
    for (game_name, cond, learner_id, phase), reps in grouped.items():
        if phase == 0:
            rep_scores = [np.mean([float(r["score"]) for r in rows]) for rows in reps.values()]
            phase0_means[(game_name, cond, learner_id)] = float(np.mean(rep_scores))

    summary_rows: list[dict[str, Any]] = []
    for (game_name, cond, learner_id, phase), reps in sorted(grouped.items()):
        rep_means = np.array(
            [float(np.mean([float(r["score"]) for r in rows])) for _, rows in sorted(reps.items())],
            dtype=np.float64,
        )
        all_rows = [r for rows in reps.values() for r in rows]
        n_eval = len(all_rows)
        win_rate = sum(1 for r in all_rows if r["outcome"] == "win") / n_eval if n_eval else 0.0
        draw_rate = sum(1 for r in all_rows if r["outcome"] == "draw") / n_eval if n_eval else 0.0
        loss_rate = sum(1 for r in all_rows if r["outcome"] == "loss") / n_eval if n_eval else 0.0
        mean_score = float(np.mean(rep_means))
        baseline = phase0_means.get((game_name, cond, learner_id), mean_score)
        ci_type, ci_low, ci_high = paired_bootstrap_ci(rep_means, seed=phase * 31 + len(learner_id))

        summary_rows.append(
            {
                "schema_version": 1,
                "run_id": run_id,
                "game": game_name,
                "condition": cond,
                "learner": learner_id,
                "phase": phase,
                "n_replicates": len(rep_means),
                "n_eval_games": n_eval,
                "mean_score": round(mean_score, 6),
                "win_rate": round(win_rate, 6),
                "draw_rate": round(draw_rate, 6),
                "loss_rate": round(loss_rate, 6),
                "uncertainty_type": ci_type,
                "ci_low": round(ci_low, 6),
                "ci_high": round(ci_high, 6),
                "baseline_score": round(baseline, 6),
                "improvement": round(mean_score - baseline, 6),
            }
        )
    return summary_rows
