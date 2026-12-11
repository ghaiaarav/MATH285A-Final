import numpy as np
import pytest

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DataMarket
from battle8.games.spleef import SpleefGame
from battle8.learners.sa import SimulatedAnnealingLearner, acceptance_probability, reflect


def test_reflection_symmetry_and_metropolis_probability():
    assert reflect(np.array([-3, -1, 0, 1, 3, 5]), 1).tolist() == [1, -1, 0, 1, -1, 1]
    assert acceptance_probability(0.1, 0.2) == 1
    assert acceptance_probability(-0.2, 0.2) == pytest.approx(np.exp(-1))
    assert acceptance_probability(-1, 1e-9) == 0


def test_annealing_cools_rejects_and_keeps_best():
    game = SpleefGame()
    learner = SimulatedAnnealingLearner()
    rng = np.random.default_rng(31)
    learner.initialize(game, game.common_baseline(), rng, {"sa": {"iterations": 3, "rollouts": 2}})
    ledger = BudgetLedger(1, learner.current_policy(), budget_mode="work")

    class Objective:
        def __init__(self):
            self.values = iter([0.5, 1.0, 0.0, 0.5])

        def simulate(self, policy, *, seed, n, paired_sides):
            assert n == 2 and paired_sides
            return {"mean_score": next(self.values), "n": n}

    result = learner.adapt(DataMarket([], ledger), ledger, Objective(), rng)
    proposals = [event.payload for event in result.events if event.event_type == "proposal"]
    assert [row["temperature"] for row in proposals] == pytest.approx([0.25, 0.225, 0.2025])
    assert result.policy.weights == pytest.approx(proposals[0]["proposed"])
    assert result.optimizer_steps == 3 and not result.timed_out
    restored = SimulatedAnnealingLearner()
    assert restored.restore(learner.checkpoint(), game).policy_hash() == result.policy.policy_hash()


def test_deadline_keeps_phase_zero_policy():
    game = SpleefGame()
    baseline = game.common_baseline()
    learner = SimulatedAnnealingLearner()
    rng = np.random.default_rng(1)
    learner.initialize(game, baseline, rng, {})
    ledger = BudgetLedger(0.000001, baseline, budget_mode="work")
    result = learner.adapt(DataMarket([], ledger), ledger, SimulatorAccess(game, ledger), rng)
    assert result.timed_out and result.policy.policy_hash() == baseline.policy_hash()
