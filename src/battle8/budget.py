"""Monotonic wall-clock / work-unit budget ledger, atomic checkpointing, and budgeted simulator."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .games.base import Game, Policy, play_match
from .learners.base import AlgorithmEvent, BudgetExhausted


class BudgetLedger:
    """Enforces adaptation window budgets without double-charging virtual data fees."""

    def __init__(
        self,
        budget_seconds: float,
        initial_policy: Policy,
        budget_mode: str = "wall",
        work_unit_seconds: float = 0.0001,
        checkpoint_path: Path | None = None,
    ):
        if budget_seconds <= 0:
            raise ValueError("budget_seconds must be positive")
        if budget_mode not in ("wall", "work"):
            raise ValueError(f"Invalid budget_mode: {budget_mode!r}")
        self.budget_seconds = float(budget_seconds)
        self.budget_mode = budget_mode
        self.work_unit_seconds = float(work_unit_seconds)
        self.checkpoint_path = checkpoint_path

        self._start_wall = time.perf_counter()
        self.charged_data_seconds: float = 0.0
        self.work_units: float = 0.0
        self.bytes_acquired: int = 0
        self.records_by_tier: dict[str, int] = {}
        self.simulated_games: int = 0
        self.optimizer_steps: int = 0
        self.events: list[AlgorithmEvent] = []

        self.last_committed_policy: Policy = initial_policy
        self.has_committed: bool = False

    def elapsed_active_seconds(self) -> float:
        if self.budget_mode == "work":
            return self.work_units * self.work_unit_seconds
        return max(0.0, time.perf_counter() - self._start_wall)

    def effective_seconds(self) -> float:
        return self.elapsed_active_seconds() + self.charged_data_seconds

    def remaining_seconds(self) -> float:
        return max(0.0, self.budget_seconds - self.effective_seconds())

    def check(self, extra_virtual_s: float = 0.0, work_units: float = 0.0) -> None:
        extra_work_s = work_units * self.work_unit_seconds if self.budget_mode == "work" else 0.0
        projected = self.effective_seconds() + extra_virtual_s + extra_work_s
        if projected > self.budget_seconds:
            raise BudgetExhausted(
                f"Projected effective time {projected:.4f}s exceeds budget {self.budget_seconds:.4f}s"
            )

    def charge_data(self, tier: str, count: int, virtual_cost: float, byte_count: int) -> None:
        self.check(extra_virtual_s=virtual_cost)
        self.charged_data_seconds += float(virtual_cost)
        self.bytes_acquired += int(byte_count)
        if count > 0:
            self.records_by_tier[tier] = self.records_by_tier.get(tier, 0) + int(count)

    def charge_work(self, units: float) -> None:
        if units <= 0:
            return
        self.check(work_units=units)
        self.work_units += float(units)

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        idx = len(self.events)
        self.events.append(
            AlgorithmEvent(
                event_type=event_type,
                payload=dict(payload),
                elapsed_s=round(self.elapsed_active_seconds(), 6),
                charged_s=round(self.charged_data_seconds, 6),
                event_index=idx,
            )
        )

    def commit(self, policy: Policy, step_count: int = 0) -> None:
        self.check()
        self.last_committed_policy = policy
        self.has_committed = True
        if step_count > 0:
            self.optimizer_steps += int(step_count)
        self.log_event(
            "commit",
            {
                "policy_hash": policy.policy_hash(),
                "optimizer_steps": self.optimizer_steps,
            },
        )
        if self.checkpoint_path is not None:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.checkpoint_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(policy.to_payload(), ensure_ascii=True, sort_keys=True),
                encoding="utf-8",
            )
            for attempt in range(10):
                try:
                    os.replace(tmp_path, self.checkpoint_path)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.05 * (attempt + 1))


class SimulatorAccess:
    """Budget-aware hypothetical match simulator using public game rules and an explicit opponent model."""

    def __init__(
        self,
        game: Game,
        budget: BudgetLedger,
        allow_oracle: bool = False,
        true_opponent: Policy | None = None,
    ):
        self.game = game
        self.budget = budget
        self.allow_oracle = allow_oracle
        self._true_opponent = true_opponent

    def simulate(
        self,
        policy: Policy,
        opponent_model: Policy | None = None,
        seed: int = 0,
        n: int = 10,
        paired_sides: bool = True,
        oracle_rollout: bool = False,
    ) -> dict[str, Any]:
        if oracle_rollout:
            if not self.allow_oracle or self._true_opponent is None:
                raise PermissionError("Oracle rollouts are disabled in this experimental condition")
            opp = self._true_opponent
        else:
            opp = opponent_model if opponent_model is not None else self.game.common_baseline()

        train_openings = self.game.opening_pool("train")
        scores: list[float] = []
        wins = 0
        draws = 0
        losses = 0
        opp_action_counts: dict[str, int] = {}

        for i in range(n):
            self.budget.check(work_units=10.0)
            side = (i % 2) if paired_sides else 0
            match_seed = int(seed) + (i // 2 if paired_sides else i)
            opening = train_openings[match_seed % len(train_openings)] if train_openings else None
            res = play_match(
                game=self.game,
                learner_policy=policy,
                opponent_policy=opp,
                seed=match_seed,
                side=side,
                opening=opening,
                record_events=False,
            )
            self.budget.simulated_games += 1
            if self.budget.budget_mode == "work":
                self.budget.work_units += max(1.0, float(res["turns"]))

            s = float(res["score"])
            scores.append(s)
            if s == 1.0:
                wins += 1
            elif s == 0.5:
                draws += 1
            else:
                losses += 1
            for k, v in res["opponent_action_counts"].items():
                opp_action_counts[k] = opp_action_counts.get(k, 0) + int(v)

        arr = np.asarray(scores, dtype=np.float64)
        mean_score = float(np.mean(arr)) if len(arr) else 0.0
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return {
            "n": len(scores),
            "mean_score": mean_score,
            "se": se,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "scores": scores,
            "opponent_action_counts": opp_action_counts,
            "oracle_used": oracle_rollout,
        }
