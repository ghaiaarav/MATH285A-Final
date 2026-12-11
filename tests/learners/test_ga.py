import numpy as np

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DataMarket
from battle8.games.spleef import SpleefGame
from battle8.learners.ga import GeneticAlgorithmLearner, offspring, tournament


def test_tournament_and_reproducible_genes():
    assert tournament([0.1, 0.9, 0.3], np.random.default_rng(4)) == 1
    left, right = np.arange(8.0), -np.arange(8.0)
    for rate in (0.0, 1.0):
        a, mask = offspring(left, right, np.random.default_rng(12), rate, 20, 8)
        b, same_mask = offspring(left, right, np.random.default_rng(12), rate, 20, 8)
        assert np.array_equal(a, b) and np.array_equal(mask, same_mask)
        assert (np.abs(a) <= 8).all()
        if rate == 0:
            assert np.array_equal(np.abs(a), left)


def test_ga_uses_public_paid_rollouts_and_preserves_elite():
    game = SpleefGame(max_plies=6)
    baseline = game.common_baseline()
    rng = np.random.default_rng(15)
    learner = GeneticAlgorithmLearner()
    learner.initialize(game, baseline, rng, {"ga": {"rollouts": 2, "population": 3, "generations": 2}})
    budget = BudgetLedger(1, baseline, budget_mode="work")
    result = learner.adapt(DataMarket([], budget), budget, SimulatorAccess(game, budget), rng)
    events = [event.payload for event in result.events if event.event_type == "generation"]
    assert len(events) == 2 and budget.simulated_games >= 6
    assert max(events[1]["fitness"]) >= max(events[0]["fitness"])
    assert len(learner.checkpoint()["memory"]["population"]) == 3
