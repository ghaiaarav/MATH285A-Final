"""Tournament selection, uniform crossover, mutation, and elitism."""

import numpy as np

from .sa import _FeatureLearner, _RolloutObjective, reflect


def tournament(scores, rng, size=3):
    ids = rng.choice(len(scores), size=min(size, len(scores)), replace=False)
    return int(max(ids, key=lambda index: (scores[index], -index)))


def offspring(left, right, rng, mutation_rate, sigma, bound):
    inherit_left = rng.random(left.size) < 0.5
    mutated = rng.random(left.size) < mutation_rate
    mutation = rng.normal(0, sigma, left.size) * mutated
    return reflect(np.where(inherit_left, left, right) + mutation, bound), mutated


class GeneticAlgorithmLearner(_FeatureLearner):
    id = "ga"
    name = "Genetic algorithm"
    color = "green"
    defaults = {"rollouts": 4, "population": 6, "generations": 6, "mutation_rate": 0.35,
                "sigma": 1.0, "bound": 16.0}

    def _adapt(self, market, budget, sim, rng):
        cfg = self.settings
        size, rate, sigma, bound = int(cfg["population"]), float(cfg["mutation_rate"]), float(cfg["sigma"]), float(cfg["bound"])
        if not (size >= 2 and 0 <= rate <= 1 and sigma > 0 and bound > 0):
            raise ValueError("Invalid genetic search parameters")
        objective = _RolloutObjective(self, budget, sim, rng)
        best = objective(self.policy)
        population = [np.asarray(weights) for weights in self.memory.get("population", [])]
        generation = self.memory.get("generation", 0)
        if not population:
            center = self.policy.weights
            population = [center] + [reflect(center + rng.normal(0, sigma, center.size), bound) for _ in range(size - 1)]
        for _ in range(int(cfg["generations"])):
            scores = []
            for index, point in enumerate(population):
                budget.charge_work(1)
                candidate = self._candidate(point)
                value = objective(candidate)
                scores.append(value)
                budget.log_event("fitness", {"generation": generation, "member": index,
                                             "fitness": value, "n": objective.n, "seed": objective.seed})
                if value > best:
                    self._commit(budget, candidate, 1)
                    best = value
            elite = int(np.argmax(scores))
            budget.log_event("generation", {"generation": generation, "elite": elite, "fitness": scores})
            next_population = [population[elite]]
            for index in range(1, size):
                budget.charge_work(1)
                left, right = (tournament(scores, rng) for _ in range(2))
                child, mutated = offspring(population[left], population[right], rng, rate, sigma, bound)
                next_population.append(child)
                budget.log_event("mutation", {"generation": generation + 1, "child": index,
                                              "parents": [left, right], "coordinates": np.flatnonzero(mutated).tolist(),
                                              "weights": child.tolist()})
            population = next_population
            generation += 1
            self._commit(budget, self.policy, 1)
            self.memory = {"population": [point.tolist() for point in population], "generation": generation}
