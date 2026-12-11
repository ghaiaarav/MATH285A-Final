"""On-policy REINFORCE for the shared linear softmax feature policy."""

import math

import numpy as np

from ..games.base import Action
from .base import BudgetExhausted
from .sa import _FeatureLearner


def log_policy_gradient(features, weights, selected, tau):
    """Return grad log pi(action) and pi(action) over the legal action rows."""
    logits = (features @ weights) / tau
    exponential = np.exp(logits - logits.max())
    probs = exponential / exponential.sum()
    return (features[selected] - probs @ features) / tau, float(probs[selected])


class PolicyGradientSGDLearner(_FeatureLearner):
    id = "sgd"
    name = "Stochastic policy gradient"
    color = "cyan"
    defaults = {"learning_rate": 0.08, "gradient_norm_cap": 4.0, "max_trajectories": 32,
                "purchase_fraction": 0.30}

    def _trajectory_gradient(self, trajectory, budget):
        state = self.game.deserialize_state(trajectory["initial_state"])
        gradient = np.zeros_like(self.policy.weights)
        decisions = 0
        for event in trajectory["events"]:
            budget.check()
            actor = event["actor"]
            action = Action.from_dict(event["action"])
            if actor == 0:
                legal = self.game.legal_actions(state, actor)
                budget.charge_work(max(1, len(legal)))
                features = np.stack([self.game.action_features(state, actor, move) for move in legal])
                derivative, probability = log_policy_gradient(features, self.policy.weights,
                                                               legal.index(action), self.policy.tau)
                logged = event.get("action_prob")
                if logged is None or not math.isclose(logged, probability, rel_tol=1e-6, abs_tol=1e-10):
                    raise ValueError("Logged action probability disagrees with the frozen behavior policy")
                gradient += derivative
                decisions += 1
            state, _ = self.game.step(state, action, player=actor)
        reward = float(trajectory["score"])
        if self.game.terminal(state) is None or self.game.reward(state, 0) != reward:
            raise ValueError("Trajectory payoff disagrees with replay")
        return (reward - 0.5) * gradient, decisions

    def _adapt(self, market, budget, sim, rng):
        cfg = self.settings
        tier = "full_trajectories"
        if tier not in market.allowed_tiers():
            return "Full trajectories are unavailable for on-policy learning"
        fraction = float(cfg["purchase_fraction"])
        rate, norm_cap = float(cfg["learning_rate"]), float(cfg["gradient_norm_cap"])
        if not (0 < fraction < 1 and rate > 0 and norm_cap > 0):
            raise ValueError("Invalid policy gradient settings")
        ids = market.available_match_ids()
        ids = [ids[i] for i in rng.permutation(len(ids))[:int(cfg["max_trajectories"])]]
        allowance = fraction * budget.remaining_seconds()
        while ids and market.quote(tier, match_ids=ids) > allowance:
            ids.pop()
        if not ids:
            return "No affordable full trajectories"
        trajectories = market.purchase_trajectories(ids)
        total = np.zeros_like(self.policy.weights)
        decisions = 0
        processed = []
        longest = 0.0
        for trajectory in trajectories:
            if processed and budget.remaining_seconds() <= longest * 1.15:
                break
            before = budget.elapsed_active_seconds()
            try:
                gradient, turns = self._trajectory_gradient(trajectory, budget)
            except BudgetExhausted:
                break
            longest = max(longest, budget.elapsed_active_seconds() - before)
            total += gradient
            decisions += turns
            processed.append(float(trajectory["score"]))
        if not decisions:
            return "No complete trajectories with learner decisions"
        gradient = total / len(processed)
        norm = float(np.linalg.norm(gradient))
        scale = norm_cap / norm if norm > norm_cap else 1.0
        candidate = self._candidate(self.policy.weights + rate * scale * gradient)
        budget.check()
        budget.log_event("gradient_step", {"trajectories": len(processed), "decisions": decisions,
                                           "behavior_hash": self.policy.policy_hash(),
                                           "gradient": gradient.tolist(), "gradient_norm": norm,
                                           "mean_return": float(np.mean(processed)),
                                           "delta": (candidate.weights - self.policy.weights).tolist()})
        self._commit(budget, candidate, 1)
