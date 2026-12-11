import unittest

import numpy as np

from src.learning import belief, expected_scores, minimax, softmax
from src.policies import Cutoff, Pressure, Survival
from src.spleef_game import Action, Config, State, initial_state, play
from src.tournament import evaluate_history, series


class LearningTests(unittest.TestCase):
    def test_minimax_solves_each_role_separately(self):
        matrix = np.array([[1, -1], [-0.5, 0.5]])
        p, q, value = minimax(matrix)
        np.testing.assert_allclose(p, [1 / 3, 2 / 3])
        np.testing.assert_allclose(q, [0.5, 0.5])
        self.assertAlmostEqual(value, 0)
        np.testing.assert_allclose(expected_scores(matrix, 1, np.array([1, 0])), [-1, 1])

    def test_prior_and_small_temperature(self):
        np.testing.assert_allclose(belief(np.array([0.25, 0.75]), [0, 0], 2), [0.625, 0.375])
        np.testing.assert_allclose(softmax(np.array([100, 101, 102]), 1e-6), [0, 0, 1])

    def test_zero_budget_and_reset(self):
        matrix = np.array([[1, -1], [-0.5, 0.5]])
        static, other, _ = minimax(matrix)
        fixed = np.array([0.1, 0.9])
        args = matrix, (static, other), ("adaptive", "fixed"), (None, fixed)
        longer = list(series(*args, 5, 1234))
        new = list(series(*args, 0, 1234))
        self.assertEqual(len(longer[-1].observations[0]), 5)
        self.assertEqual(new[0].observations, ((), ()))
        self.assertEqual(new[0].seed, longer[-1].seed)
        np.testing.assert_allclose(new[0].probabilities[0], static)

    def test_exact_history_total_with_known_best_response(self):
        matrix = np.array([[1, -1], [-0.5, 0.5]])
        p, q, _ = minimax(matrix)
        result = evaluate_history(matrix, matrix, (p, q), np.array([1, 0]), 0, "recent", 5, 2, 0.2)
        np.testing.assert_allclose(result, [1, 0, 0])


class RedesignedArenaTests(unittest.TestCase):
    def test_symmetry_and_safe_spawn(self):
        for layout in ("bridges", "channels"):
            for row in (2, 3, 4):
                state = initial_state(Config(layout=layout), row)
                self.assertEqual({(6 - x, 6 - y) for x, y in state.solid}, state.solid)
                self.assertEqual(tuple(6 - v for v in state.positions[0]), state.positions[1])
                self.assertTrue(set(state.positions) <= state.solid)

    def test_cutoff_targets_a_bridge_before_the_occupied_tile(self):
        import random

        state = State(frozenset({(1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (5, 3)}),
                      ((1, 2), (4, 2)), inventory=(1, 0))
        self.assertEqual(Cutoff().choose(state, 0, Config(cutoff_connectivity=True), random.Random(11)),
                         Action("throw", (3, 2)))

    def test_live_callbacks_match_the_saved_trace(self):
        turns, starts = [], []
        result = play(Pressure(), Survival(), 43, Config(layout="channels"),
                      on_start=starts.append, on_turn=turns.append)
        self.assertEqual(starts, [result["start"]])
        self.assertEqual(turns, result["trace"])
