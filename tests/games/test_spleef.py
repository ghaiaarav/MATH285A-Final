"""Unit tests for 11x11 Spleef rules, symmetry, features, and deterministic replay."""

from __future__ import annotations

import unittest

import numpy as np

from battle8.games.base import Action, play_match
from battle8.games.spleef import SpleefGame, SpleefState
from battle8.opponents.spleef import make_spleef_opponent


class TestSpleefGame(unittest.TestCase):
    def setUp(self) -> None:
        self.game = SpleefGame(size=11, max_plies=150, layout="solid_11")

    def test_move_crumbles_departed_tile_and_break_kills_adjacent_opponent(self) -> None:
        s0 = self.game.initial_state(seed=0, side=0, opening={"opening_id": "mid", "row": 5})
        self.assertEqual(s0.positions, ((2, 5), (8, 5)))
        self.assertEqual(len(s0.solid), 121)

        # Player 0 moves right from (2,5) to (3,5); (2,5) must crumble.
        s1, _ = self.game.step(s0, Action("move", (3, 5)), player=0)
        self.assertEqual(s1.positions[0], (3, 5))
        self.assertNotIn((2, 5), s1.solid)
        self.assertEqual(len(s1.solid), 120)
        self.assertEqual(s1.turn_player, 1)

        # Set up adjacent state and verify player 0 breaking opponent's tile wins immediately.
        adj = SpleefState(
            turn_player=0,
            ply=10,
            side=0,
            opening_id="mid",
            size=11,
            solid=s1.solid,
            positions=((5, 5), (6, 5)),
            alive=(True, True),
            max_plies=150,
            layout="solid_11",
        )
        s_win, _ = self.game.step(adj, Action("break", (6, 5)), player=0)
        self.assertEqual(self.game.terminal(s_win), "fall")
        self.assertEqual(self.game.reward(s_win, 0), 1.0)
        self.assertEqual(self.game.reward(s_win, 1), 0.0)

    def test_stranded_wait_collapses_player_and_illegal_raises(self) -> None:
        stranded = SpleefState(
            turn_player=0,
            ply=4,
            side=0,
            opening_id="mid",
            size=11,
            solid=frozenset({(0, 0), (10, 10)}),
            positions=((0, 0), (10, 10)),
            alive=(True, True),
            max_plies=150,
            layout="solid_11",
        )
        legal = self.game.legal_actions(stranded, 0)
        self.assertEqual(legal, [Action("wait")])
        s_end, _ = self.game.step(stranded, Action("wait"), player=0)
        self.assertEqual(self.game.terminal(s_end), "fall")
        self.assertEqual(self.game.reward(s_end, 0), 0.0)
        self.assertEqual(self.game.reward(s_end, 1), 1.0)

        with self.assertRaises(ValueError):
            self.game.step(stranded, Action("move", (0, 1)), player=0)

    def test_max_plies_draw(self) -> None:
        s0 = self.game.initial_state(seed=1, side=0)
        near_end = SpleefState(
            turn_player=0,
            ply=150,
            side=0,
            opening_id="mid",
            size=11,
            solid=s0.solid,
            positions=s0.positions,
            alive=(True, True),
            max_plies=150,
            layout="solid_11",
        )
        self.assertEqual(self.game.terminal(near_end), "max_plies")
        self.assertEqual(self.game.reward(near_end, 0), 0.5)
        self.assertEqual(self.game.reward(near_end, 1), 0.5)

    def test_side_symmetry_and_replay_consistency(self) -> None:
        tactics = self.game.public_tactics()
        opp = make_spleef_opponent(depth=1, eps=0.0)
        res = play_match(
            self.game,
            tactics["survival"],
            opp,
            seed=42,
            side=0,
            learner_rng=np.random.default_rng(10),
            opponent_rng=np.random.default_rng(20),
            record_events=True,
        )
        replayed = self.game.replay(res["initial_state"], res["events"])
        self.assertEqual(replayed["final_state_hash"], res["final_state_hash"])
        self.assertEqual(replayed["terminal_reason"], res["termination_reason"])
        self.assertEqual(replayed["score_player0"], res["score"])

        # Side=0 vs side=1 starting positions must be 180-degree symmetric on the same opening.
        s0 = self.game.initial_state(seed=5, side=0, opening={"opening_id": "r2", "row": 2})
        s1 = self.game.initial_state(seed=5, side=1, opening={"opening_id": "r2", "row": 2})
        self.assertEqual(s0.positions[0], s1.positions[1])
        self.assertEqual(s0.positions[1], s1.positions[0])

    def test_action_features_shape_and_finite(self) -> None:
        s0 = self.game.initial_state(seed=0, side=0)
        for act in self.game.legal_actions(s0, 0):
            vec = self.game.action_features(s0, 0, act)
            self.assertEqual(vec.shape, (self.game.action_feature_dim,))
            self.assertTrue(np.all(np.isfinite(vec)))


if __name__ == "__main__":
    unittest.main()
