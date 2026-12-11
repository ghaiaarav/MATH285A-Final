"""Stochastic Fictitious Play (SFP) learner — smoothed belief over opponent profile + softmax response."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..games.base import Action, Game, GameState, MixturePolicy, Policy, SoftmaxFeaturePolicy
from .base import AdaptResult, BudgetExhausted, BudgetProtocol, DataMarketProtocol, Learner, SimulatorAccessProtocol


def _build_library(game: Game) -> dict[str, Policy]:
    lib: dict[str, Policy] = {"baseline": game.common_baseline()}
    for k, pol in game.public_tactics().items():
        lib[k] = pol
    dim = game.action_feature_dim
    if game.name == "spleef" and dim == 8:
        lib["tactical_hunter"] = SoftmaxFeaturePolicy(
            np.array([8.0, 2.5, 2.5, 1.0, 2.0, 1.5, 0.4, -5.0]), tau=0.35, policy_id="sfp_hunter"
        )
        lib["area_denier"] = SoftmaxFeaturePolicy(
            np.array([8.0, 4.5, 4.0, 0.2, 3.0, 1.5, 0.3, -6.0]), tau=0.35, policy_id="sfp_denier"
        )
    elif game.name == "chess" and dim == 8:
        lib["tactical_sharp"] = SoftmaxFeaturePolicy(
            np.array([10.0, 8.0, 1.0, 0.4, 9.0, 0.6, 0.4, 5.0]), tau=0.35, policy_id="sfp_sharp"
        )
        lib["solid_positional"] = SoftmaxFeaturePolicy(
            np.array([6.0, 9.0, 0.5, 0.9, 6.0, 1.2, 0.8, 5.5]), tau=0.35, policy_id="sfp_solid"
        )
    return lib


class StochasticFictitiousPlayLearner(Learner):
    id = "sfp"
    name = "Stochastic Fictitious Play"
    color = "blue"

    def __init__(self, tau: float = 0.25, prior_strength: float = 4.0, blend: float = 0.7):
        self.tau = float(tau)
        self.prior_strength = float(prior_strength)
        self.blend = float(blend)
        self._game: Game | None = None
        self._library: dict[str, Policy] = {}
        self._arm_names: list[str] = []
        self._opp_names: list[str] = []
        self._belief: np.ndarray = np.array([], dtype=np.float64)
        self._opp_counts: np.ndarray = np.array([], dtype=np.float64)
        self._payoff_sum: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._payoff_n: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._response_probs: np.ndarray = np.array([], dtype=np.float64)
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
        self._library = _build_library(game)
        self._arm_names = sorted(self._library.keys())
        tactics = game.public_tactics()
        self._opp_names = sorted(tactics.keys()) if tactics else ["baseline"]
        k_r = len(self._arm_names)
        k_o = len(self._opp_names)

        self._opp_counts = np.zeros(k_o, dtype=np.float64)
        self._belief = np.full(k_o, 1.0 / k_o, dtype=np.float64)
        # Optimistic 0.5 prior payoff matrix refined via budgeted rollouts.
        self._payoff_sum = np.full((k_r, k_o), 0.5, dtype=np.float64)
        self._payoff_n = np.ones((k_r, k_o), dtype=np.float64)
        self._response_probs = np.full(k_r, 1.0 / k_r, dtype=np.float64)
        self._deployed = baseline_policy
        self._phase = 0

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        assert self._deployed is not None
        return self._deployed.act(state, player, game, rng)

    def current_policy(self) -> Policy:
        assert self._deployed is not None
        return self._deployed

    def _infer_opponent_counts(self, summaries: list[dict[str, Any]]) -> np.ndarray:
        """Map observed opponent action/feature summaries onto public opponent archetype counts."""
        k_o = len(self._opp_names)
        counts = np.zeros(k_o, dtype=np.float64)
        if not summaries:
            return counts

        # Use normalized public action statistics to softly attribute games to opponent profiles.
        for rec in summaries:
            act_counts = rec.get("opponent_action_counts", {})
            total_act = max(1, sum(int(v) for v in act_counts.values()))
            feats = rec.get("terminal_features", {})
            turns = float(rec.get("turns", 40))

            # Heuristic archetype signatures from public action frequencies & terminal features.
            break_ratio = float(act_counts.get("break", 0)) / total_act
            move_ratio = float(act_counts.get("move", 0)) / total_act
            comp_diff = float(feats.get("component_diff", 0.0))
            mat_delta = float(feats.get("material_delta", 0.0))
            center_delta = float(feats.get("center_occupancy_delta", 0.0))

            weights = np.ones(k_o, dtype=np.float64)
            for idx, name in enumerate(self._opp_names):
                if "pressure" in name or "greedy" in name:
                    weights[idx] = 1.0 + 3.0 * break_ratio + (1.0 if turns < 45 else 0.0) + max(0.0, -mat_delta) * 0.15
                elif "cutoff" in name or "tempo" in name:
                    weights[idx] = 1.0 + 2.0 * break_ratio + max(0.0, -comp_diff) * 0.1 + max(0.0, -center_delta) * 0.3
                elif "survival" in name or "safety" in name:
                    weights[idx] = 1.0 + 3.0 * move_ratio + (1.0 if turns > 60 else 0.0)
                else:
                    weights[idx] = 1.0 + move_ratio + break_ratio
            counts += weights / np.sum(weights)
        return counts

    def adapt(
        self,
        market: DataMarketProtocol,
        budget: BudgetProtocol,
        sim: SimulatorAccessProtocol,
        rng: np.random.Generator,
    ) -> AdaptResult:
        assert self._game is not None and self._deployed is not None
        self._phase += 1
        tactics = self._game.public_tactics()
        opp_policies = [tactics[n] if n in tactics else self._game.common_baseline() for n in self._opp_names]

        try:
            # 1. Acquire affordable action_summaries (fall back to batch_summary if tier disabled or budget tight).
            ids = market.available_match_ids()
            tiers = market.allowed_tiers()
            acquired_summaries: list[dict[str, Any]] = []
            if "action_summaries" in tiers and ids:
                rem = budget.remaining_seconds()
                # Reserve at least 55% of remaining budget for budgeted payoff estimation rollouts.
                data_cap = max(0.0, 0.45 * rem)
                sample_n = len(ids)
                while sample_n > 0 and market.quote("action_summaries", count=sample_n) > data_cap:
                    sample_n = int(sample_n * 0.6)
                if sample_n >= 5:
                    chosen_idx = rng.choice(len(ids), size=sample_n, replace=False) if sample_n < len(ids) else np.arange(len(ids))
                    chosen_ids = [ids[int(i)] for i in chosen_idx]
                    acquired_summaries = market.purchase_action_summaries(chosen_ids)
                elif "batch_summary" in tiers and market.quote("batch_summary") <= budget.remaining_seconds() * 0.5:
                    bs = market.purchase_batch_summary()
                    # Weak pseudo-observation from aggregate game length.
                    acquired_summaries = [{"turns": bs["mean_turns"], "opponent_action_counts": {}, "terminal_features": {}}]
            elif "batch_summary" in tiers and market.quote("batch_summary") <= budget.remaining_seconds() * 0.5:
                bs = market.purchase_batch_summary()
                acquired_summaries = [{"turns": bs["mean_turns"], "opponent_action_counts": {}, "terminal_features": {}}]

            delta_counts = self._infer_opponent_counts(acquired_summaries)
            self._opp_counts += delta_counts
            alpha = self.prior_strength / len(self._opp_names)
            self._belief = (self._opp_counts + alpha) / np.sum(self._opp_counts + alpha)
            budget.log_event(
                "belief_update",
                {
                    "phase": self._phase,
                    "summaries_used": len(acquired_summaries),
                    "belief": {n: round(float(b), 5) for n, b in zip(self._opp_names, self._belief)},
                },
            )

            def commit_mixture() -> None:
                A = self._payoff_sum / self._payoff_n
                u = A @ self._belief
                scaled = (u - np.max(u)) / self.tau
                br = np.exp(scaled)
                br /= np.sum(br)
                self._response_probs = (1.0 - self.blend) * self._response_probs + self.blend * br
                self._response_probs /= np.sum(self._response_probs)
                candidate = MixturePolicy(
                    policies=self._library,
                    probs=dict(zip(self._arm_names, self._response_probs.tolist())),
                    policy_id=f"sfp_p{self._phase}",
                    per_match_sample=True,
                )
                budget.commit(candidate, step_count=1)
                self._deployed = candidate

            # 2. Estimate payoff matrix A_ij via budgeted simulations, focusing on high-belief opponent archetypes.
            steps = 0
            opp_order = np.argsort(-self._belief)
            max_sim_s = 0.0
            reserve = max(0.04, 0.08 * budget.budget_seconds)
            while budget.remaining_seconds() > reserve + max_sim_s:
                budget.check()
                j = int(opp_order[steps % len(opp_order)])
                i = int((steps // len(opp_order)) % len(self._arm_names))
                arm_pol = self._library[self._arm_names[i]]
                opp_pol = opp_policies[j]
                roll_n = 2 if budget.remaining_seconds() < 0.8 else 4
                t_before = budget.elapsed_active_seconds()
                sim_res = sim.simulate(
                    policy=arm_pol,
                    opponent_model=opp_pol,
                    seed=int(rng.integers(0, 2**30)),
                    n=roll_n,
                    paired_sides=True,
                )
                max_sim_s = max(max_sim_s, budget.elapsed_active_seconds() - t_before)
                n_done = int(sim_res["n"])
                if n_done > 0:
                    self._payoff_sum[i, j] += float(np.sum(sim_res["scores"]))
                    self._payoff_n[i, j] += n_done
                steps += 1
                budget.log_event(
                    "rollout_result",
                    {
                        "arm": self._arm_names[i],
                        "opp_archetype": self._opp_names[j],
                        "n": n_done,
                        "mean_score": round(float(sim_res["mean_score"]), 4),
                    },
                )

                # Commit updated mixture frequently so tight budgets keep an atomic update.
                if steps % 2 == 0 or budget.remaining_seconds() <= reserve + max_sim_s:
                    commit_mixture()

            if not budget.has_committed or steps % 2 != 0:
                commit_mixture()
            return AdaptResult(policy=self._deployed, events=budget.events, optimizer_steps=budget.optimizer_steps)
        except BudgetExhausted:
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
            "opp_counts": self._opp_counts.tolist(),
            "belief": self._belief.tolist(),
            "payoff_sum": self._payoff_sum.tolist(),
            "payoff_n": self._payoff_n.tolist(),
            "response_probs": self._response_probs.tolist(),
            "deployed_policy": self._deployed.to_payload(),
        }

    def restore(self, payload: dict[str, Any], game: Game) -> Policy:
        self._game = game
        self._library = _build_library(game)
        self._arm_names = sorted(self._library.keys())
        tactics = game.public_tactics()
        self._opp_names = sorted(tactics.keys()) if tactics else ["baseline"]
        self._phase = int(payload.get("phase", 0))
        self._opp_counts = np.asarray(payload["opp_counts"], dtype=np.float64)
        self._belief = np.asarray(payload["belief"], dtype=np.float64)
        self._payoff_sum = np.asarray(payload["payoff_sum"], dtype=np.float64)
        self._payoff_n = np.asarray(payload["payoff_n"], dtype=np.float64)
        self._response_probs = np.asarray(payload["response_probs"], dtype=np.float64)

        dep = payload["deployed_policy"]
        if dep.get("type") == "mixture":
            probs = {name: float(dep["arms"][name]["prob"]) for name in self._arm_names}
            self._deployed = MixturePolicy(
                policies=self._library,
                probs=probs,
                policy_id=str(dep.get("id", f"sfp_p{self._phase}")),
                per_match_sample=bool(dep.get("per_match_sample", True)),
            )
        else:
            self._deployed = SoftmaxFeaturePolicy.from_payload(dep)
        return self._deployed
