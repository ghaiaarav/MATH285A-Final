import numpy as np

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DataMarket
from battle8.games.spleef import SpleefGame
from battle8.learners.cem import CrossEntropyMethodLearner, update_distribution


def test_elite_moments_and_variance_floor():
    mean, variance = update_distribution(np.array([0.0, 0.0]), np.ones(2),
                                         np.array([[1., 2.], [3., 2.]]), 1.0, 0.04)
    assert np.allclose(mean, [2, 2])
    assert np.allclose(variance, [1, 0.04])
    mean, variance = update_distribution(np.array([0.0]), np.ones(1), np.array([[2.], [2.]]), 0.5, 0.04)
    assert np.allclose(mean, [1.0]) and np.allclose(variance, [1.5])


def test_cem_updates_distribution_and_roundtrips_checkpoint():
    game = SpleefGame(max_plies=6)
    baseline = game.common_baseline()
    rng = np.random.default_rng(16)
    learner = CrossEntropyMethodLearner()
    learner.initialize(game, baseline, rng, {"cem": {"rollouts": 2, "samples": 4, "iterations": 2}})
    ledger = BudgetLedger(1, baseline, budget_mode="work")
    result = learner.adapt(DataMarket([], ledger), ledger, SimulatorAccess(game, ledger), rng)
    events = [event.payload for event in result.events if event.event_type == "elite_update"]
    assert len(events) == 2 and ledger.simulated_games >= 16
    assert all(len(event["elite"]) == 2 and min(event["variance"]) >= 0.04 for event in events)
    restored = CrossEntropyMethodLearner()
    assert restored.restore(learner.checkpoint(), game).policy_hash() == result.policy.policy_hash()
    assert restored.checkpoint() == learner.checkpoint()
