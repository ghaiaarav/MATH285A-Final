"""Simulated annealing with reflected, symmetric random-walk proposals."""

import math

import numpy as np

from ..games.base import SoftmaxFeaturePolicy
from .base import AdaptResult, BudgetExhausted, Learner


def reflect(point, bound):
    """Fold real coordinates into [-bound, bound] without clipping."""
    folded = (point + bound) % (4 * bound)
    return bound - np.abs(folded - 2 * bound)


def acceptance_probability(delta, temperature):
    return math.exp(min(0.0, delta / temperature))


class _InsufficientRolloutTime(Exception):
    """The next seed panel would probably overrun the remaining window."""


class _FeatureLearner(Learner):
    """Shared frozen representation, checkpointing, and rollout accounting."""

    defaults = {}

    def initialize(self, game, baseline_policy, rng, config):
        if not isinstance(baseline_policy, SoftmaxFeaturePolicy):
            raise TypeError("This learner requires the shared softmax baseline")
        self.game = game
        self.policy = baseline_policy
        self.settings = {**self.defaults, **config.get(self.id, {})}
        self.memory = {}

    def current_policy(self):
        return self.policy

    def act(self, state, player, game, rng):
        return self.policy.act(state, player, game, rng)

    def checkpoint(self):
        return {"policy": self.policy.to_payload(), "settings": self.settings, "memory": self.memory}

    def restore(self, payload, game):
        saved = payload["settings"]
        self.initialize(game, SoftmaxFeaturePolicy.from_payload(payload["policy"]), None, {self.id: saved})
        self.memory = payload["memory"]
        return self.policy

    def _candidate(self, weights):
        # Use exactly the parameters that survive serialization.
        return SoftmaxFeaturePolicy(np.round(weights, 8), self.policy.tau, f"{self.id}_softmax")

    def _commit(self, budget, candidate, steps):
        budget.commit(candidate, step_count=steps)
        self.policy = candidate

    def adapt(self, market, budget, sim, rng):
        start = len(budget.events)
        previous_steps = budget.optimizer_steps
        try:
            if budget.remaining_seconds() <= 0:
                raise BudgetExhausted("Adaptation budget is empty")
            notes = self._adapt(market, budget, sim, rng)
        except BudgetExhausted as exc:
            return AdaptResult(self.policy, budget.events[start:],
                               budget.optimizer_steps - previous_steps, timed_out=True, notes=str(exc))
        except _InsufficientRolloutTime as exc:
            notes = str(exc)
        return AdaptResult(self.policy, budget.events[start:], budget.optimizer_steps - previous_steps,
                           notes=notes or "")


class _RolloutObjective:
    """Estimate fitness under a fixed seed panel against the public baseline."""

    def __init__(self, learner, budget, sim, rng):
        self.learner = learner
        self.budget = budget
        self.sim = sim
        self.seed = int(rng.integers(0, 2**62))
        self.n = int(learner.settings["rollouts"])
        if self.n < 2 or self.n % 2:
            raise ValueError("Rollout count must be positive and even")
        self.minimum_seconds = 0.0
        self.cache = {}

    def __call__(self, policy):
        key = policy.policy_hash()
        if key not in self.cache:
            self.budget.check()
            if self.budget.remaining_seconds() <= self.minimum_seconds:
                raise _InsufficientRolloutTime("Stopped before the next complete rollout panel")
            before = self.budget.elapsed_active_seconds()
            result = self.sim.simulate(policy, seed=self.seed, n=self.n, paired_sides=True)
            self.budget.check()
            cost = self.budget.elapsed_active_seconds() - before
            self.minimum_seconds = max(self.minimum_seconds, cost)
            if result["n"] != self.n:
                raise RuntimeError("Simulator returned an incomplete rollout panel")
            self.cache[key] = float(result["mean_score"])
        return self.cache[key]


class SimulatedAnnealingLearner(_FeatureLearner):
    id = "sa"
    name = "Simulated annealing"
    color = "orange"
    defaults = {"rollouts": 4, "iterations": 24, "sigma": 0.8, "bound": 16.0,
                "temperature": 0.25, "cooling": 0.90, "floor": 0.015}

    def _adapt(self, market, budget, sim, rng):
        cfg = self.settings
        bound, sigma, temp, cooling, floor = (
            float(cfg[key]) for key in ("bound", "sigma", "temperature", "cooling", "floor")
        )
        if not (bound > 0 and sigma > 0 and temp >= floor > 0 and 0 < cooling < 1):
            raise ValueError("Invalid annealing schedule or proposal")
        objective = _RolloutObjective(self, budget, sim, rng)
        current = reflect(np.asarray(self.memory.get("position", self.policy.weights)), bound)
        incumbent = best = objective(self.policy)
        score = incumbent if np.array_equal(np.round(current, 8), self.policy.weights) else objective(self._candidate(current))
        for index in range(int(cfg["iterations"])):
            budget.charge_work(1)
            proposed = reflect(current + rng.normal(0, sigma, current.shape), bound)
            candidate = self._candidate(proposed)
            value = objective(candidate)
            probability = acceptance_probability(value - score, temp)
            budget.log_event("proposal", {"step": index, "current": current.tolist(),
                                          "proposed": proposed.tolist(), "score": score,
                                          "proposed_score": value, "temperature": temp,
                                          "accept_probability": probability, "n": objective.n,
                                          "seed": objective.seed})
            accepted = rng.random() < probability
            budget.log_event("accept" if accepted else "reject", {"step": index})
            if accepted:
                current, score = proposed, value
            if value > best:
                best, deployed = value, candidate
            else:
                deployed = self.policy
            self._commit(budget, deployed, 1)
            self.memory = {"position": current.tolist()}
            temp = max(floor, temp * cooling)
