"""Multi-Armed Bandit (MAB) learner — UCB1 arm updates over a frozen policy portfolio."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..games.base import Action, Game, GameState, MixturePolicy, Policy, SoftmaxFeaturePolicy
from .base import AdaptResult, BudgetExhausted, BudgetProtocol, DataMarketProtocol, Learner, SimulatorAccessProtocol


def _build_arms(game: Game) -> dict[str, Policy]:
    arms: dict[str, Policy] = {"baseline": game.common_baseline()}
    for name, pol in game.public_tactics().items():
        if len(arms) < 8:
            arms[name] = pol
    dim = game.action_feature_dim
    if game.name == "spleef" and dim == 8:
        arms["greedy_kill"] = SoftmaxFeaturePolicy(
            np.array([9.0, 2.5, 2.0, 1.0, 2.0, 1.5, 0.3, -5.5]), tau=0.30, policy_id="mab_greedy_kill"
        )
        arms["area_mobility"] = SoftmaxFeaturePolicy(
            np.array([8.0, 4.0, 4.5, 0.2, 3.5, 1.5, 0.4, -6.5]), tau=0.30, policy_id="mab_area_mobility"
        )
    elif game.name == "chess" and dim == 8:
        arms["tactical_sharp"] = SoftmaxFeaturePolicy(
            np.array([10.0, 8.0, 1.0, 0.4, 9.0, 0.6, 0.4, 5.0]), tau=0.35, policy_id="mab_sharp"
        )
        arms["solid_positional"] = SoftmaxFeaturePolicy(
            np.array([6.0, 9.0, 0.5, 0.9, 6.0, 1.2, 0.8, 5.5]), tau=0.35, policy_id="mab_solid"
        )
    elif len(arms) < 8:
        arms["feature_balanced"] = SoftmaxFeaturePolicy(
            np.ones(dim, dtype=np.float64) * 0.5, tau=0.5, policy_id="mab_feature_balanced"
        )
    return dict(sorted(arms.items())[:8])


class MultiArmedBanditLearner(Learner):
    id = "mab"
    name = "Multi-Armed Bandit"
    color = "teal"

    def __init__(self, ucb_c: float = 0.6, explore_floor: float = 0.12):
        self.ucb_c = float(ucb_c)
        self.explore_floor = float(explore_floor)
        self._game: Game | None = None
        self._arms: dict[str, Policy] = {}
        self._arm_names: list[str] = []
        self._counts: np.ndarray = np.array([], dtype=np.float64)
        self._means: np.ndarray = np.array([], dtype=np.float64)
        self._deployed: Policy | None = None
        self._phase: int = 0

    def initialize(
        self,
        game: Game,
        baseline_policy: Policy,
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> None:
        self._game = game
        self._arms = _build_arms(game)
        self._arm_names = sorted(self._arms.keys())
        k = len(self._arm_names)
        self._counts = np.zeros(k, dtype=np.float64)
        self._means = np.full(k, 0.5, dtype=np.float64)
        # Phase 0 must match the shared cold-start baseline policy hash.
        self._deployed = baseline_policy
        self._phase = 0

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        assert self._deployed is not None
        return self._deployed.act(state, player, game, rng)

    def current_policy(self) -> Policy:
        assert self._deployed is not None
        return self._deployed

    def _ucb_scores(self) -> np.ndarray:
        total = max(1.0, float(np.sum(self._counts)))
        scores = np.zeros(len(self._arm_names), dtype=np.float64)
        for i in range(len(self._arm_names)):
            if self._counts[i] <= 0:
                scores[i] = 1.0 + self.ucb_c * np.sqrt(np.log(total + 1.0))
            else:
                scores[i] = self._means[i] + self.ucb_c * np.sqrt(np.log(total + 1.0) / self._counts[i])
        return scores

    def _allocation_from_ucb(self, ucb: np.ndarray) -> np.ndarray:
        k = len(ucb)
        probs = np.full(k, self.explore_floor / k, dtype=np.float64)
        # Prioritize any unpulled arms first, else concentrate remaining probability on top UCB arms.
        unpulled = np.where(self._counts <= 0)[0]
        if len(unpulled) > 0:
            probs[unpulled] += (1.0 - self.explore_floor) / len(unpulled)
        else:
            logits = (ucb - np.max(ucb)) / 0.15
            w = np.exp(logits)
            w /= np.sum(w)
            probs += (1.0 - self.explore_floor) * w
        return probs / np.sum(probs)

    def adapt(
        self,
        market: DataMarketProtocol,
        budget: BudgetProtocol,
        sim: SimulatorAccessProtocol,
        rng: np.random.Generator,
    ) -> AdaptResult:
        assert self._game is not None and self._deployed is not None
        self._phase += 1
        name_to_idx = {name: i for i, name in enumerate(self._arm_names)}

        try:
            ids = market.available_match_ids()
            tiers = market.allowed_tiers()
            updated_from_data = 0

            # Cheap per-game summaries carry arm_id and score without expensive trajectories.
            if "game_summaries" in tiers and ids:
                rem = budget.remaining_seconds()
                cap = rem * 0.75
                n_take = len(ids)
                while n_take > 0 and market.quote("game_summaries", count=n_take) > cap:
                    n_take = int(n_take * 0.6)
                if n_take > 0:
                    summaries = market.purchase_game_summaries(ids[:n_take])
                    for rec in summaries:
                        arm = rec.get("arm_id")
                        if arm in name_to_idx:
                            i = name_to_idx[arm]
                            self._counts[i] += 1.0
                            self._means[i] += (float(rec["score"]) - self._means[i]) / self._counts[i]
                            updated_from_data += 1
            elif "batch_summary" in tiers and market.quote("batch_summary") <= budget.remaining_seconds() * 0.3:
                bs = market.purchase_batch_summary()
                if "baseline" in name_to_idx and self._counts[name_to_idx["baseline"]] == 0:
                    i = name_to_idx["baseline"]
                    self._counts[i] = float(bs["count"])
                    self._means[i] = float(bs["mean_score"])

            def build_and_commit() -> MixturePolicy:
                ucb = self._ucb_scores()
                probs = self._allocation_from_ucb(ucb)
                candidate = MixturePolicy(
                    policies=self._arms,
                    probs=dict(zip(self._arm_names, probs.tolist())),
                    policy_id=f"mab_p{self._phase}",
                    per_match_sample=True,
                )
                self._deployed = candidate
                budget.commit(candidate, step_count=1)
                return candidate

            if updated_from_data > 0 and budget.remaining_seconds() > 0.04:
                build_and_commit()

            # Spend remaining budget running quick simulations on unpulled or high-UCB arms.
            max_sim_s = 0.0
            reserve = max(0.04, 0.08 * budget.budget_seconds)
            sim_steps = 0
            while budget.remaining_seconds() > reserve + max_sim_s:
                budget.check()
                ucb = self._ucb_scores()
                best_i = int(np.argmax(ucb))
                t_before = budget.elapsed_active_seconds()
                sim_res = sim.simulate(
                    policy=self._arms[self._arm_names[best_i]],
                    opponent_model=None,
                    seed=int(rng.integers(0, 2**30)),
                    n=2,
                    paired_sides=True,
                )
                max_sim_s = max(max_sim_s, budget.elapsed_active_seconds() - t_before)
                for r in sim_res["scores"]:
                    self._counts[best_i] += 1.0
                    self._means[best_i] += (float(r) - self._means[best_i]) / self._counts[best_i]
                sim_steps += 1
                if sim_steps % 4 == 0:
                    build_and_commit()

            ucb = self._ucb_scores()
            probs = self._allocation_from_ucb(ucb)
            budget.log_event(
                "arm_update",
                {
                    "phase": self._phase,
                    "from_data": updated_from_data,
                    "counts": {n: int(c) for n, c in zip(self._arm_names, self._counts)},
                    "means": {n: round(float(m), 4) for n, m in zip(self._arm_names, self._means)},
                    "ucb": {n: round(float(u), 4) for n, u in zip(self._arm_names, ucb)},
                    "allocation": {n: round(float(p), 4) for n, p in zip(self._arm_names, probs)},
                },
            )
            build_and_commit()
            return AdaptResult(policy=self._deployed, events=budget.events, optimizer_steps=budget.optimizer_steps)
        except BudgetExhausted:
            ucb = self._ucb_scores()
            probs = self._allocation_from_ucb(ucb)
            if budget.has_committed:
                self._deployed = budget.last_committed_policy
            return AdaptResult(
                policy=self._deployed,
                events=budget.events,
                optimizer_steps=budget.optimizer_steps,
                timed_out=True,
            )

    def checkpoint(self) -> dict[str, Any]:
        assert self._deployed is not None
        return {
            "learner_id": self.id,
            "phase": self._phase,
            "counts": self._counts.tolist(),
            "means": self._means.tolist(),
            "deployed_policy": self._deployed.to_payload(),
        }

    def restore(self, payload: dict[str, Any], game: Game) -> Policy:
        self._game = game
        self._arms = _build_arms(game)
        self._arm_names = sorted(self._arms.keys())
        self._phase = int(payload.get("phase", 0))
        self._counts = np.asarray(payload["counts"], dtype=np.float64)
        self._means = np.asarray(payload["means"], dtype=np.float64)
        dep = payload["deployed_policy"]
        if dep.get("type") == "mixture":
            probs = {name: float(dep["arms"][name]["prob"]) for name in self._arm_names}
            self._deployed = MixturePolicy(
                policies=self._arms,
                probs=probs,
                policy_id=str(dep.get("id", f"mab_p{self._phase}")),
                per_match_sample=bool(dep.get("per_match_sample", True)),
            )
        else:
            self._deployed = SoftmaxFeaturePolicy.from_payload(dep)
        return self._deployed
