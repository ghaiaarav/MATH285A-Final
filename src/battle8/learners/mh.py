"""Metropolis-Hastings (MH) learner — fixed-temperature MCMC sampling over frozen-noise target."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..games.base import Action, Game, GameState, MixturePolicy, Policy, SoftmaxFeaturePolicy
from .base import AdaptResult, BudgetExhausted, BudgetProtocol, DataMarketProtocol, Learner, SimulatorAccessProtocol


class MetropolisHastingsLearner(Learner):
    id = "mh"
    name = "Metropolis-Hastings"
    color = "magenta"

    def __init__(
        self,
        beta: float = 8.0,
        prior_sigma: float = 2.5,
        proposal_sigma: float = 0.65,
        tau: float = 0.5,
        burn_in: int = 3,
    ):
        self.beta = float(beta)
        self.prior_sigma = float(prior_sigma)
        self.proposal_sigma = float(proposal_sigma)
        self.tau = float(tau)
        self.burn_in = int(burn_in)
        self._game: Game | None = None
        self._chain_weights: np.ndarray = np.array([], dtype=np.float64)
        self._deployed: Policy | None = None
        self._phase: int = 0
        self._accept_total: int = 0
        self._steps_total: int = 0

    def initialize(
        self,
        game: Game,
        baseline_policy: Policy,
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> None:
        self._game = game
        if isinstance(baseline_policy, SoftmaxFeaturePolicy):
            self._chain_weights = baseline_policy.weights.copy()
            self.tau = float(baseline_policy.tau)
        else:
            self._chain_weights = np.zeros(game.action_feature_dim, dtype=np.float64)
        self._deployed = baseline_policy
        self._phase = 0
        self._accept_total = 0
        self._steps_total = 0

    def act(self, state: GameState, player: int, game: Game, rng: np.random.Generator) -> Action:
        assert self._deployed is not None
        return self._deployed.act(state, player, game, rng)

    def current_policy(self) -> Policy:
        assert self._deployed is not None
        return self._deployed

    def _log_prior(self, w: np.ndarray) -> float:
        return -0.5 * float(np.sum((w / self.prior_sigma) ** 2))

    def _surrogate_opponent(self, action_summaries: list[dict[str, Any]]) -> Policy:
        assert self._game is not None
        tactics = self._game.public_tactics()
        if not tactics:
            return self._game.common_baseline()
        # Pick public opponent archetype closest to observed action profile.
        if action_summaries:
            total_breaks = sum(int(r.get("opponent_action_counts", {}).get("break", 0)) for r in action_summaries)
            total_moves = sum(int(r.get("opponent_action_counts", {}).get("move", 0)) for r in action_summaries)
            if total_breaks > total_moves and "cutoff" in tactics:
                return tactics["cutoff"]
            if "pressure" in tactics:
                return tactics["pressure"]
        return tactics.get("pressure", self._game.common_baseline())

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
            # Acquire small sample of action summaries to choose frozen surrogate for this epoch.
            summaries: list[dict[str, Any]] = []
            ids = market.available_match_ids()
            tiers = market.allowed_tiers()
            if "action_summaries" in tiers and ids:
                n_take = min(len(ids), 25)
                if market.quote("action_summaries", count=n_take) <= budget.remaining_seconds() * 0.25:
                    summaries = market.purchase_action_summaries(ids[:n_take])
            elif "batch_summary" in tiers and market.quote("batch_summary") <= budget.remaining_seconds() * 0.2:
                market.purchase_batch_summary()

            opp_model = self._surrogate_opponent(summaries)
            # Freeze common rollout seed bank & evaluation cache for the epoch so target p(w) is stationary.
            epoch_seed = int(rng.integers(0, 2**29))
            eval_n = 2 if budget.budget_seconds <= 1.5 else 4
            score_cache: dict[tuple[float, ...], float] = {}
            max_eval_s = 0.0

            def frozen_f(w: np.ndarray) -> float:
                nonlocal max_eval_s
                key = tuple(np.round(w, 6).tolist())
                if key in score_cache:
                    return score_cache[key]
                t_before = budget.elapsed_active_seconds()
                pol = SoftmaxFeaturePolicy(w, tau=self.tau, policy_id="mh_eval")
                res = sim.simulate(pol, opponent_model=opp_model, seed=epoch_seed, n=eval_n, paired_sides=True)
                max_eval_s = max(max_eval_s, budget.elapsed_active_seconds() - t_before)
                val = float(res["mean_score"])
                score_cache[key] = val
                return val

            curr_w = self._chain_weights.copy()
            curr_f = frozen_f(curr_w)
            curr_log_p = self.beta * curr_f + self._log_prior(curr_w)
            post_burn_samples: list[np.ndarray] = []
            local_step = 0
            local_accepts = 0
            reserve = max(0.03, 0.08 * budget.budget_seconds)

            while budget.remaining_seconds() > reserve + max_eval_s:
                budget.check()
                # Symmetric Gaussian proposal q(w'|w) = q(w|w').
                prop_w = np.clip(curr_w + rng.normal(0.0, self.proposal_sigma, size=dim), -6.0, 6.0)
                prop_f = frozen_f(prop_w)
                prop_log_p = self.beta * prop_f + self._log_prior(prop_w)

                log_ratio = prop_log_p - curr_log_p
                accepted = bool(log_ratio >= 0.0 or np.log(max(1e-12, float(rng.random()))) < log_ratio)
                local_step += 1
                self._steps_total += 1
                if accepted:
                    curr_w = prop_w
                    curr_f = prop_f
                    curr_log_p = prop_log_p
                    local_accepts += 1
                    self._accept_total += 1

                budget.log_event(
                    "accept" if accepted else "reject",
                    {
                        "step": local_step,
                        "log_ratio": round(float(log_ratio), 4),
                        "f_hat": round(float(curr_f), 4),
                        "accept_rate": round(local_accepts / local_step, 4),
                    },
                )
                if local_step > self.burn_in:
                    post_burn_samples.append(curr_w.copy())
                    budget.log_event(
                        "chain_sample",
                        {"sample_idx": len(post_burn_samples), "f_hat": round(float(curr_f), 4)},
                    )

                # Periodically commit ensemble over post-burn-in chain states (or current state).
                if local_step % 3 == 0:
                    pool = post_burn_samples[-6:] if post_burn_samples else [curr_w]
                    sub_policies = {
                        f"s{idx}": SoftmaxFeaturePolicy(w, tau=self.tau, policy_id=f"mh_p{self._phase}_s{idx}")
                        for idx, w in enumerate(pool)
                    }
                    candidate = MixturePolicy(
                        policies=sub_policies,
                        probs={k: 1.0 / len(sub_policies) for k in sub_policies},
                        policy_id=f"mh_p{self._phase}",
                        per_match_sample=True,
                    )
                    self._chain_weights = curr_w.copy()
                    self._deployed = candidate
                    budget.commit(candidate, step_count=1)

            self._chain_weights = curr_w.copy()
            pool = post_burn_samples[-6:] if post_burn_samples else [curr_w]
            sub_policies = {
                f"s{idx}": SoftmaxFeaturePolicy(w, tau=self.tau, policy_id=f"mh_p{self._phase}_s{idx}")
                for idx, w in enumerate(pool)
            }
            candidate = MixturePolicy(
                policies=sub_policies,
                probs={k: 1.0 / len(sub_policies) for k in sub_policies},
                policy_id=f"mh_p{self._phase}",
                per_match_sample=True,
            )
            self._deployed = candidate
            budget.commit(candidate, step_count=1)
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
            "chain_weights": self._chain_weights.tolist(),
            "accept_total": self._accept_total,
            "steps_total": self._steps_total,
            "deployed_policy": self._deployed.to_payload(),
        }

    def restore(self, payload: dict[str, Any], game: Game) -> Policy:
        self._game = game
        self._phase = int(payload.get("phase", 0))
        self._chain_weights = np.asarray(payload["chain_weights"], dtype=np.float64)
        self._accept_total = int(payload.get("accept_total", 0))
        self._steps_total = int(payload.get("steps_total", 0))
        dep = payload["deployed_policy"]
        if dep.get("type") == "mixture":
            sub_policies: dict[str, Policy] = {}
            probs: dict[str, float] = {}
            for name, arm_spec in dep["arms"].items():
                sub_policies[name] = SoftmaxFeaturePolicy.from_payload(arm_spec["policy"])
                probs[name] = float(arm_spec["prob"])
            self._deployed = MixturePolicy(
                policies=sub_policies,
                probs=probs,
                policy_id=str(dep.get("id", f"mh_p{self._phase}")),
                per_match_sample=bool(dep.get("per_match_sample", True)),
            )
        else:
            self._deployed = SoftmaxFeaturePolicy.from_payload(dep)
        return self._deployed
