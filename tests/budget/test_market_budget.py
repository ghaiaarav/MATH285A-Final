"""Unit tests for DataMarket tier isolation, pricing, caching, and BudgetLedger enforcement."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from battle8.budget import BudgetLedger, SimulatorAccess
from battle8.data_market import DEFAULT_PRICES, DataMarket
from battle8.games.base import SoftmaxFeaturePolicy
from battle8.games.spleef import SpleefGame
from battle8.learners.base import BudgetExhausted


def _fake_records(n: int = 10) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "match_id": f"m_{i}",
                "seed": 100 + i,
                "side": i % 2,
                "opening_id": "train_r5",
                "arm_id": "survival" if i % 2 == 0 else "pressure",
                "outcome": "win" if i % 2 == 0 else "loss",
                "score": 1.0 if i % 2 == 0 else 0.0,
                "turns": 20 + i,
                "termination_reason": "fall",
                "initial_state": {"dummy": True},
                "events": [{"turn": 0, "actor": 0, "action": {"kind": "move", "value": [3, 5]}, "state_hash": "abc"}],
                "final_state_hash": "def",
                "learner_action_counts": {"move": 10, "break": 5},
                "opponent_action_counts": {"move": 9, "break": 6},
                "terminal_features": {"self_component": 12.0},
            }
        )
    return rows


class TestDataMarketAndBudget(unittest.TestCase):
    def test_tier_isolation_and_caching_no_double_charge(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        ledger = BudgetLedger(budget_seconds=5.0, initial_policy=base, budget_mode="work")
        market = DataMarket(_fake_records(10), budget=ledger, prices=DEFAULT_PRICES, price_multiplier=2.0)

        bs = market.purchase_batch_summary()
        self.assertEqual(bs["count"], 10)
        self.assertNotIn("events", bs)
        self.assertNotIn("opponent_action_counts", bs)
        self.assertAlmostEqual(ledger.charged_data_seconds, 2.0 * 0.02, places=6)

        # Cached re-read must incur zero extra virtual cost.
        prev_charge = ledger.charged_data_seconds
        _ = market.purchase_batch_summary()
        self.assertEqual(ledger.charged_data_seconds, prev_charge)

        gs = market.purchase_game_summaries(["m_0", "m_1"])
        self.assertEqual(len(gs), 2)
        self.assertNotIn("events", gs[0])
        self.assertNotIn("opponent_action_counts", gs[0])
        expected_gs = 2.0 * (0.05 + 0.0001 * 2)
        self.assertAlmostEqual(ledger.charged_data_seconds, prev_charge + expected_gs, places=6)

        # Purchasing m_0 again + m_2 should only charge for 1 unpurchased game (m_2).
        prev_charge = ledger.charged_data_seconds
        gs2 = market.purchase_game_summaries(["m_0", "m_2"])
        self.assertEqual(len(gs2), 2)
        self.assertAlmostEqual(ledger.charged_data_seconds, prev_charge + 2.0 * (0.05 + 0.0001 * 1), places=6)

        asum = market.purchase_action_summaries(["m_0"])
        self.assertNotIn("events", asum[0])
        self.assertIn("opponent_action_counts", asum[0])

    def test_affordability_blocks_expensive_purchase_and_disables_oracle(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        ledger = BudgetLedger(budget_seconds=0.10, initial_policy=base, budget_mode="work")
        # 100 full trajectories cost 0.05 + 0.40 = 0.45s > 0.10s.
        market = DataMarket(_fake_records(100), budget=ledger, prices=DEFAULT_PRICES, price_multiplier=1.0)
        with self.assertRaises(BudgetExhausted):
            market.purchase_trajectories()
        # Rejected purchase must not have mutated charged_data_seconds.
        self.assertEqual(ledger.charged_data_seconds, 0.0)

        sim = SimulatorAccess(game=g, budget=ledger, allow_oracle=False)
        with self.assertRaises(PermissionError):
            sim.simulate(base, oracle_rollout=True)

    def test_atomic_checkpoint_fallback(self) -> None:
        g = SpleefGame()
        base = g.common_baseline()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "atomic.json"
            ledger = BudgetLedger(budget_seconds=1.0, initial_policy=base, budget_mode="work", checkpoint_path=ckpt)
            better = SoftmaxFeaturePolicy(np.ones(g.action_feature_dim), tau=0.5, policy_id="better")
            ledger.commit(better, step_count=1)
            self.assertTrue(ckpt.exists())
            self.assertEqual(ledger.last_committed_policy.policy_hash(), better.policy_hash())


if __name__ == "__main__":
    unittest.main()
