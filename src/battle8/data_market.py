"""Read-only tiered DataMarket with virtual pricing, caching, and strict tier isolation."""

from __future__ import annotations

import json
from typing import Any

from .budget import BudgetLedger

DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "batch_summary": {"base_s": 0.02, "per_game_s": 0.0},
    "game_summaries": {"base_s": 0.05, "per_game_s": 0.0001},
    "action_summaries": {"base_s": 0.08, "per_game_s": 0.0003},
    "full_trajectories": {"base_s": 0.05, "per_game_s": 0.004},
}


def _json_bytes(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))


class DataMarket:
    """Server-side batch telemetry broker. Learners only see purchased tiers."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        budget: BudgetLedger,
        prices: dict[str, dict[str, float]] | None = None,
        price_multiplier: float = 1.0,
        allowed_tiers: tuple[str, ...] = (
            "batch_summary",
            "game_summaries",
            "action_summaries",
            "full_trajectories",
        ),
    ):
        self._records: dict[str, dict[str, Any]] = {str(r["match_id"]): r for r in records}
        self._ordered_ids: list[str] = [str(r["match_id"]) for r in records]
        self._budget = budget
        self._prices = prices or DEFAULT_PRICES
        self._price_multiplier = float(price_multiplier)
        self._allowed_tiers = tuple(allowed_tiers)
        self._purchased_batch_summary: dict[str, Any] | None = None
        self._purchased_by_tier: dict[str, dict[str, dict[str, Any]]] = {
            "game_summaries": {},
            "action_summaries": {},
            "full_trajectories": {},
        }

    def available_match_ids(self) -> list[str]:
        return list(self._ordered_ids)

    def allowed_tiers(self) -> tuple[str, ...]:
        return self._allowed_tiers

    def _require_tier(self, tier: str) -> None:
        if tier not in self._allowed_tiers:
            raise PermissionError(f"Tier {tier!r} is disabled in this condition (allowed: {self._allowed_tiers})")

    def quote(self, tier: str, count: int | None = None, match_ids: list[str] | None = None) -> float:
        self._require_tier(tier)
        if tier == "batch_summary":
            if self._purchased_batch_summary is not None:
                return 0.0
            spec = self._prices["batch_summary"]
            return self._price_multiplier * float(spec["base_s"])

        target_ids = self._ordered_ids if match_ids is None else [str(mid) for mid in match_ids]
        if count is not None:
            target_ids = target_ids[: max(0, int(count))]
        cached = self._purchased_by_tier[tier]
        unpurchased = [mid for mid in target_ids if mid in self._records and mid not in cached]
        if not unpurchased:
            return 0.0
        spec = self._prices[tier]
        return self._price_multiplier * (float(spec["base_s"]) + float(spec["per_game_s"]) * len(unpurchased))

    def purchase_batch_summary(self) -> dict[str, Any]:
        self._require_tier("batch_summary")
        self._budget.check()
        if self._purchased_batch_summary is not None:
            return dict(self._purchased_batch_summary)

        cost = self.quote("batch_summary")
        n = len(self._ordered_ids)
        wins = sum(1 for r in self._records.values() if r["score"] == 1.0)
        draws = sum(1 for r in self._records.values() if r["score"] == 0.5)
        losses = sum(1 for r in self._records.values() if r["score"] == 0.0)
        mean_score = sum(float(r["score"]) for r in self._records.values()) / n if n else 0.0
        mean_turns = sum(int(r["turns"]) for r in self._records.values()) / n if n else 0.0
        side0 = [float(r["score"]) for r in self._records.values() if int(r["side"]) == 0]
        side1 = [float(r["score"]) for r in self._records.values() if int(r["side"]) == 1]

        summary = {
            "count": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "mean_score": mean_score,
            "mean_turns": mean_turns,
            "mean_score_side0": sum(side0) / len(side0) if side0 else 0.0,
            "mean_score_side1": sum(side1) / len(side1) if side1 else 0.0,
        }
        b = _json_bytes(summary)
        self._budget.charge_data("batch_summary", 1, cost, b)
        self._budget.charge_work(1.0)
        self._purchased_batch_summary = summary
        self._budget.log_event("data_purchase", {"tier": "batch_summary", "count": 1, "cost_s": cost, "bytes": b})
        return dict(summary)

    def _purchase_per_game(self, tier: str, match_ids: list[str] | None, builder) -> list[dict[str, Any]]:
        self._require_tier(tier)
        self._budget.check()
        target_ids = self._ordered_ids if match_ids is None else [str(mid) for mid in match_ids]
        unknown = [mid for mid in target_ids if mid not in self._records]
        if unknown:
            raise KeyError(f"Unknown match_ids requested: {unknown[:3]}")

        cached = self._purchased_by_tier[tier]
        new_ids = [mid for mid in target_ids if mid not in cached]
        if new_ids:
            spec = self._prices[tier]
            cost = self._price_multiplier * (float(spec["base_s"]) + float(spec["per_game_s"]) * len(new_ids))
            built = {mid: builder(self._records[mid]) for mid in new_ids}
            b = _json_bytes(built)
            self._budget.charge_data(tier, len(new_ids), cost, b)
            self._budget.charge_work(float(len(new_ids)))
            cached.update(built)
            self._budget.log_event(
                "data_purchase",
                {"tier": tier, "count": len(new_ids), "cost_s": cost, "bytes": b},
            )
        return [dict(cached[mid]) for mid in target_ids]

    def purchase_game_summaries(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]:
        def build(rec: dict[str, Any]) -> dict[str, Any]:
            return {
                "match_id": rec["match_id"],
                "seed": rec["seed"],
                "side": rec["side"],
                "opening_id": rec["opening_id"],
                "arm_id": rec.get("arm_id"),
                "outcome": rec["outcome"],
                "score": rec["score"],
                "turns": rec["turns"],
                "termination_reason": rec["termination_reason"],
                "terminal_features": dict(rec.get("terminal_features", {})),
            }

        return self._purchase_per_game("game_summaries", match_ids, build)

    def purchase_action_summaries(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]:
        def build(rec: dict[str, Any]) -> dict[str, Any]:
            return {
                "match_id": rec["match_id"],
                "side": rec["side"],
                "score": rec["score"],
                "turns": rec["turns"],
                "arm_id": rec.get("arm_id"),
                "learner_action_counts": dict(rec.get("learner_action_counts", {})),
                "opponent_action_counts": dict(rec.get("opponent_action_counts", {})),
                "terminal_features": dict(rec.get("terminal_features", {})),
            }

        return self._purchase_per_game("action_summaries", match_ids, build)

    def purchase_trajectories(self, match_ids: list[str] | None = None) -> list[dict[str, Any]]:
        def build(rec: dict[str, Any]) -> dict[str, Any]:
            return {
                "match_id": rec["match_id"],
                "seed": rec["seed"],
                "side": rec["side"],
                "opening_id": rec["opening_id"],
                "arm_id": rec.get("arm_id"),
                "outcome": rec["outcome"],
                "score": rec["score"],
                "turns": rec["turns"],
                "termination_reason": rec["termination_reason"],
                "initial_state": dict(rec["initial_state"]),
                "events": list(rec["events"]),
                "final_state_hash": rec["final_state_hash"],
            }

        return self._purchase_per_game("full_trajectories", match_ids, build)
