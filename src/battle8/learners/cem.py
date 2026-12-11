"""Cross-entropy optimization with a diagonal Gaussian over latent weights."""

import math

import numpy as np

from .sa import _FeatureLearner, _RolloutObjective


def update_distribution(mean, variance, elites, smoothing, variance_floor):
    """Smooth the first and second raw moments before recovering variance."""
    new_mean = (1 - smoothing) * mean + smoothing * elites.mean(axis=0)
    second = (1 - smoothing) * (variance + mean**2) + smoothing * (elites**2).mean(axis=0)
    return new_mean, np.maximum(second - new_mean**2, variance_floor)


class CrossEntropyMethodLearner(_FeatureLearner):
    id = "cem"
    name = "Cross-entropy method"
    color = "gold"
    defaults = {"rollouts": 4, "samples": 8, "iterations": 6, "elite_fraction": 0.25,
                "smoothing": 0.6, "sigma": 1.0, "variance_floor": 0.04, "bound": 16.0}

    def _adapt(self, market, budget, sim, rng):
        cfg = self.settings
        size = int(cfg["samples"])
        fraction, smoothing, sigma, floor, bound = (
            float(cfg[key]) for key in ("elite_fraction", "smoothing", "sigma", "variance_floor", "bound")
        )
        if not (size >= 2 and 0 < fraction < 1 and 0 < smoothing <= 1 and sigma > 0 and floor > 0 and bound > 0):
            raise ValueError("Invalid cross-entropy search parameters")
        center = bound * np.arctanh(np.clip(self.policy.weights / bound, -0.99, 0.99))
        mean = np.asarray(self.memory.get("mean", center))
        variance = np.asarray(self.memory.get("variance", np.full_like(mean, sigma**2)))
        generation = self.memory.get("generation", 0)
        objective = _RolloutObjective(self, budget, sim, rng)
        best = objective(self.policy)
        for _ in range(int(cfg["iterations"])):
            population = rng.normal(mean, np.sqrt(variance), size=(size, len(mean)))
            scores = []
            for index, latent in enumerate(population):
                budget.charge_work(1)
                candidate = self._candidate(bound * np.tanh(latent / bound))
                value = objective(candidate)
                scores.append(value)
                budget.log_event("candidate", {"generation": generation, "index": index,
                                               "latent": latent.tolist(), "fitness": value,
                                               "n": objective.n, "seed": objective.seed})
                if value > best:
                    self._commit(budget, candidate, 1)
                    best = value
            count = max(2, math.ceil(fraction * size))
            elite = np.argsort(-np.asarray(scores), kind="stable")[:count]
            budget.charge_work(1)
            mean, variance = update_distribution(mean, variance, population[elite], smoothing, floor)
            budget.log_event("elite_update", {"generation": generation, "elite": elite.tolist(),
                                              "threshold": scores[elite[-1]], "mean": mean.tolist(),
                                              "variance": variance.tolist()})
            generation += 1
            self._commit(budget, self.policy, 1)
            self.memory = {"mean": mean.tolist(), "variance": variance.tolist(), "generation": generation}
