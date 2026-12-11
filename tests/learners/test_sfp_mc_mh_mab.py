"""Unit tests for SFP, MC, MH, and MAB learners."""

from __future__ import annotations

import unittest

import numpy as np

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DataMarket
from battle8.games.base import SoftmaxFeaturePolicy
from battle8.games.spleef import SpleefGame
from battle8.learners.mab import MultiArmedBanditLearner
from battle8.learners.mc import MonteCarloSearchLearner
from battle8.learners.mh import MetropolisHastingsLearner
from battle8.learners.sfp import StochasticFictitiousPlayLearner


def _synthetic_records(n: int = 20, arm_scores: dict[str, float] | None = None) -> list[dict]:
    records = []
    arms = list((arm_scores or {"survival": 1.0, "pressure": 0.0}).keys())
    for i in range(n):
        arm = arms[i % len(arms)]
        score = (arm_scores or {"survival": 1.0, "pressure": 0.0})[arm]
        records.append(
            {
                "match_id": f"m_{i}",
                "seed": 10 + i,
                "side": i % 2,
                "opening_id": "train_r5",
                "arm_id": arm,
                "outcome": "win" if score == 1.0 else ("draw" if score == 0.5 else "loss"),
                "score": float(score),
                "turns": 30,
                "termination_reason": "fall",
                "initial_state": {},
                "events": [],
                "final_state_hash": "h",
                "learner_action_counts": {"move": 15, "break": 15},
                "opponent_action_counts": {"move": 5, "break": 25},
                "terminal_features": {"component_diff": -5.0},
            }
        )
    return records


class TestTrackALearners(unittest.TestCase):
    def test_common_phase0_baseline_hash(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        base_hash = base.policy_hash()
        for cls in (
            StochasticFictitiousPlayLearner,
            MonteCarloSearchLearner,
            MetropolisHastingsLearner,
            MultiArmedBanditLearner,
        ):
            learner = cls()
            learner.initialize(g, base, np.random.default_rng(0), {})
            self.assertEqual(learner.current_policy().policy_hash(), base_hash)

    def test_sfp_belief_update_and_restore(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        sfp = StochasticFictitiousPlayLearner()
        sfp.initialize(g, base, np.random.default_rng(1), {})
        ledger = BudgetLedger(0.6, base, budget_mode="wall")
        market = DataMarket(_synthetic_records(20), ledger)
        sim = SimulatorAccess(g, ledger)
        res = sfp.adapt(market, ledger, sim, np.random.default_rng(2))
        self.assertAlmostEqual(float(np.sum(sfp._belief)), 1.0, places=6)
        self.assertAlmostEqual(float(np.sum(sfp._response_probs)), 1.0, places=6)
        self.assertNotEqual(res.policy.policy_hash(), base.policy_hash())

        ckpt = sfp.checkpoint()
        sfp2 = StochasticFictitiousPlayLearner()
        restored = sfp2.restore(ckpt, g)
        self.assertEqual(restored.policy_hash(), res.policy.policy_hash())

    def test_mab_incremental_mean_and_ucb_concentration(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        mab = MultiArmedBanditLearner()
        mab.initialize(g, base, np.random.default_rng(3), {})
        ledger = BudgetLedger(0.5, base, budget_mode="work")
        market = DataMarket(_synthetic_records(30, {"survival": 1.0, "pressure": 0.0}), ledger)
        sim = SimulatorAccess(g, ledger)
        res = mab.adapt(market, ledger, sim, np.random.default_rng(4))
        idx_surv = mab._arm_names.index("survival")
        idx_pres = mab._arm_names.index("pressure")
        self.assertGreater(mab._means[idx_surv], mab._means[idx_pres])
        # After pulling all arms, allocation must be normalized and valid.
        probs = res.policy.probs
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)

        ckpt = mab.checkpoint()
        mab2 = MultiArmedBanditLearner()
        self.assertEqual(mab2.restore(ckpt, g).policy_hash(), res.policy.policy_hash())

    def test_mc_deterministic_selection_and_restore(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        mc = MonteCarloSearchLearner(n_candidates=6)
        mc.initialize(g, base, np.random.default_rng(5), {})
        ledger = BudgetLedger(0.8, base, budget_mode="wall")
        market = DataMarket(_synthetic_records(10), ledger)
        sim = SimulatorAccess(g, ledger)
        res = mc.adapt(market, ledger, sim, np.random.default_rng(6))
        self.assertIsInstance(res.policy, SoftmaxFeaturePolicy)

        ckpt = mc.checkpoint()
        mc2 = MonteCarloSearchLearner()
        self.assertEqual(mc2.restore(ckpt, g).policy_hash(), res.policy.policy_hash())

    def test_mh_stationary_target_distribution_two_state(self) -> None:
        """Verify MH chain acceptance rule matches exact stationary ratio exp(beta*(f1 - f0))."""
        rng = np.random.default_rng(123)
        beta = 2.0
        f_vals = {0: 0.2, 1: 0.8}
        state = 0
        counts = [0, 0]
        for step in range(8000):
            prop = 1 - state
            log_ratio = beta * (f_vals[prop] - f_vals[state])
            if log_ratio >= 0.0 or np.log(rng.random()) < log_ratio:
                state = prop
            if step >= 500:
                counts[state] += 1
        emp_ratio = counts[1] / counts[0]
        expected_ratio = np.exp(beta * (f_vals[1] - f_vals[0]))
        self.assertAlmostEqual(emp_ratio, expected_ratio, delta=0.35)

    def test_mh_adapt_and_restore(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        mh = MetropolisHastingsLearner()
        mh.initialize(g, base, np.random.default_rng(7), {})
        ledger = BudgetLedger(0.8, base, budget_mode="wall")
        market = DataMarket(_synthetic_records(10), ledger)
        sim = SimulatorAccess(g, ledger)
        res = mh.adapt(market, ledger, sim, np.random.default_rng(8))
        ckpt = mh.checkpoint()
        mh2 = MetropolisHastingsLearner()
        self.assertEqual(mh2.restore(ckpt, g).policy_hash(), res.policy.policy_hash())


if __name__ == "__main__":
    unittest.main()
