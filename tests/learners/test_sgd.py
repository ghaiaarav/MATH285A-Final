import numpy as np
import pytest

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DataMarket
from battle8.games.base import play_match
from battle8.games.spleef import SpleefGame
from battle8.learners.sgd import PolicyGradientSGDLearner, log_policy_gradient


def test_analytic_gradient_matches_finite_difference_and_improves_bandit():
    weights = np.array([0.1, -0.2])
    features = np.array([[0.2, 1.1], [-2.0, 0.3], [0.4, 0.5]])
    selected, tau = 1, 0.6
    gradient, probability = log_policy_gradient(features, weights, selected, tau)
    step = 1e-6
    for column, delta in enumerate(np.eye(2) * step):
        p_plus = log_policy_gradient(features, weights + delta, selected, tau)[1]
        p_minus = log_policy_gradient(features, weights - delta, selected, tau)[1]
        assert gradient[column] == pytest.approx((np.log(p_plus) - np.log(p_minus)) / (2 * step))
    assert sum(log_policy_gradient(features, weights, i, tau)[1] for i in range(3)) == pytest.approx(1)
    assert log_policy_gradient(features, weights + 0.1 * probability * gradient, selected, tau)[1] > probability
    single_gradient, single_probability = log_policy_gradient(features[:1], weights, 0, tau)
    assert single_probability == 1 and not single_gradient.any()


def test_sgd_purchases_and_reconstructs_on_policy_trajectories():
    game = SpleefGame(max_plies=12)
    baseline = game.common_baseline()
    records = [{**play_match(game, baseline, baseline, i, side=i % 2), "match_id": str(i)} for i in range(6)]
    learner = PolicyGradientSGDLearner()
    rng = np.random.default_rng(1)
    learner.initialize(game, baseline, rng, {})
    ledger = BudgetLedger(2, baseline, budget_mode="work")
    result = learner.adapt(DataMarket(records, ledger), ledger, SimulatorAccess(game, ledger), rng)
    assert ledger.records_by_tier == {"full_trajectories": 6}
    assert [event.event_type for event in ledger.events] == ["data_purchase", "gradient_step", "commit"]
    assert result.optimizer_steps == 1 and not result.timed_out
    assert ledger.simulated_games == 0
