"""Monte Carlo Search (MC) learner — successive-halving policy search with held-out validation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..games.base import Action, Game, GameState, Policy, SoftmaxFeaturePolicy
from .base import AdaptResult, BudgetExhausted, BudgetProtocol, DataMarketProtocol, Learner, SimulatorAccessProtocol


class MonteCarloSearchLearner(Learner):
    id = "mc"
    name = "Monte Carlo Search"
    color = "purple"

    def __init__(self, tau: float = 0.5, sigma: float = 0.9, n_candidates: int = 10):
        self.tau = float(tau)
        self.sigma = float(sigma)
        self.n_candidates = int(n_candidates)
        self._game: Game | None = None
        self._incumbent_weights: np.ndarray = np.array([], dtype=np.float64)
        self._incumbent_tau: float = 1.0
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
        if isinstance(baseline_policy, SoftmaxFeaturePolicy):
            self._incumbent_weights = baseline_policy.weights.copy()
            self._incumbent_tau = float(baseline_policy.tau)
        else:
            self._incumbent_weights = np.zeros(game.action_feature_dim, dtype=np.float64)
            self._incumbent_tau = 1.0
        self._deployed = baseline_policy
        self._phase = 0

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        assert self._deployed is not None
        return self._deployed.act(state, player, game, rng)

    def current_policy(self) -> Policy:
        assert self._deployed is not None
        return self._deployed

    def _surrogate_opponent(self, avg_score: float) -> Policy:
        """Construct an explicit public surrogate opponent (never the hidden benchmark)."""
        assert self._game is not None
        tactics = self._game.public_tactics()
        if avg_score < 0.35 and "cutoff" in tactics:
            return tactics["cutoff"]
        if "pressure" in tactics:
            return tactics["pressure"]
        return self._game.common_baseline()

    def adapt(
        self,
        market: DataMarketProtocol,
        budget: BudgetProtocol,
        sim: SimulatorAccessProtocol,
        rng: np.random.Generator,
    ) -> AdaptResult:
        assert self._game is not None and self._deployed is not None
        self._phase += 1
        dim = self._game.action_feature_dim

        try:
            avg_score = 0.5
            if "batch_summary" in market.allowed_tiers() and market.quote("batch_summary") < budget.remaining_seconds() * 0.2:
                bs = market.purchase_batch_summary()
                avg_score = float(bs["mean_score"])
            opp_model = self._surrogate_opponent(avg_score)

            # Generate candidate policies around current incumbent (plus sign/scale probes).
            candidates: list[np.ndarray] = [self._incumbent_weights.copy()]
            for _ in range(self.n_candidates - 1):
                scale = self.sigma / np.sqrt(self._phase)
                w = np.clip(self._incumbent_weights + rng.normal(0.0, scale, size=dim), -6.0, 6.0)
                candidates.append(w)

            # Successive halving over candidate pool.
            active_indices = list(range(len(candidates)))
            roll_per_round = 2
            round_idx = 0
            scores_by_idx: dict[int, list[float]] = {i: [] for i in active_indices}
            max_sim_s = 0.0
            reserve = max(0.05, 0.15 * budget.budget_seconds)

            while len(active_indices) > 1 and budget.remaining_seconds() > reserve + max_sim_s:
                round_idx += 1
                round_means: list[tuple[float, int]] = []
                interrupted = False
                for idx in active_indices:
                    if round_means and budget.remaining_seconds() <= reserve + max_sim_s:
                        interrupted = True
                        break
                    budget.check()
                    pol = SoftmaxFeaturePolicy(candidates[idx], tau=self.tau, policy_id=f"mc_c{idx}")
                    t_before = budget.elapsed_active_seconds()
                    res = sim.simulate(
                        policy=pol,
                        opponent_model=opp_model,
                        seed=int(rng.integers(0, 2**30)),
                        n=roll_per_round,
                        paired_sides=True,
                    )
                    max_sim_s = max(max_sim_s, budget.elapsed_active_seconds() - t_before)
                    scores_by_idx[idx].extend(res["scores"])
                    arr = np.asarray(scores_by_idx[idx], dtype=np.float64)
                    mean_s = float(np.mean(arr))
                    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.5
                    round_means.append((mean_s, idx))
                    budget.log_event(
                        "rollout_result",
                        {
                            "round": round_idx,
                            "candidate_id": idx,
                            "n_total": len(arr),
                            "mean_score": round(mean_s, 4),
                            "se": round(se, 4),
                        },
                    )

                if not round_means:
                    break
                round_means.sort(key=lambda x: x[0], reverse=True)
                keep_n = max(1, len(round_means) // 2)
                active_indices = [idx for _, idx in round_means[:keep_n]]
                roll_per_round = min(6, roll_per_round * 2)

                # Commit best-so-far midway to keep an atomic fallback ready.
                best_idx = active_indices[0]
                if best_idx != 0:
                    cand_pol = SoftmaxFeaturePolicy(
                        candidates[best_idx], tau=self.tau, policy_id=f"mc_p{self._phase}"
                    )
                    budget.commit(cand_pol, step_count=1)
                    self._incumbent_weights = candidates[best_idx].copy()
                    self._incumbent_tau = self.tau
                    self._deployed = cand_pol
                if interrupted:
                    break

            # Fresh held-out confirmation rollouts between top candidate and Phase-0/prev incumbent.
            best_idx = active_indices[0]
            n_val = 2 if budget.remaining_seconds() < 4.0 * max(0.05, max_sim_s) else 4
            est_val_s = 2.0 * max(0.04, max_sim_s) * (n_val / max(2, roll_per_round // 2))
            if best_idx != 0 and budget.remaining_seconds() > max(0.06, est_val_s):
                val_seed = int(rng.integers(0, 2**30))
                cand_pol = SoftmaxFeaturePolicy(candidates[best_idx], tau=self.tau, policy_id=f"mc_p{self._phase}")
                inc_pol = SoftmaxFeaturePolicy(self._incumbent_weights, tau=self._incumbent_tau, policy_id="mc_inc")
                c_res = sim.simulate(cand_pol, opponent_model=opp_model, seed=val_seed, n=n_val, paired_sides=True)
                i_res = sim.simulate(inc_pol, opponent_model=opp_model, seed=val_seed, n=n_val, paired_sides=True)
                if float(c_res["mean_score"]) >= float(i_res["mean_score"]):
                    self._incumbent_weights = candidates[best_idx].copy()
                    self._incumbent_tau = self.tau
                    self._deployed = cand_pol
                    budget.commit(cand_pol, step_count=1)
            elif not budget.has_committed:
                budget.commit(self._deployed, step_count=1)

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
            "incumbent_weights": self._incumbent_weights.tolist(),
            "incumbent_tau": self._incumbent_tau,
            "deployed_policy": self._deployed.to_payload(),
        }

    def restore(self, payload: dict[str, Any], game: Game) -> Policy:
        self._game = game
        self._phase = int(payload.get("phase", 0))
        self._incumbent_weights = np.asarray(payload["incumbent_weights"], dtype=np.float64)
        self._incumbent_tau = float(payload.get("incumbent_tau", 1.0))
        self._deployed = SoftmaxFeaturePolicy.from_payload(payload["deployed_policy"])
        if isinstance(self._deployed, SoftmaxFeaturePolicy):
            self._incumbent_weights = self._deployed.weights.copy()
            self._incumbent_tau = float(self._deployed.tau)
        return self._deployed
