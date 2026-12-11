import unittest
from dataclasses import replace

from src.policies import POLICIES
from src.spleef_game import Action, Config, WAIT, initial_state, legal_actions, play, step, terminal


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.state = initial_state(self.config)

    def test_shovel_removes_tile_and_earns_ball(self):
        target = (2, 3)
        state, event = step(self.state, (Action("shovel", target), WAIT), self.config)
        self.assertNotIn(target, state.solid)
        self.assertEqual(state.inventory, (1, 0))
        self.assertEqual(event["removed"], [[2, 3]])

    def test_move_onto_same_tick_removed_tile_falls(self):
        state = replace(self.state, inventory=(0, 1), positions=((2, 3), (5, 3)))
        next_state, _ = step(state, (Action("move", (3, 3)), Action("throw", (3, 3))), self.config)
        self.assertEqual(next_state.alive, (False, True))
        self.assertEqual(terminal(next_state, self.config), "fall")

    def test_projectile_range_inventory_and_cap(self):
        self.assertNotIn(Action("throw", (4, 3)), legal_actions(self.state, 0, self.config))
        armed = replace(self.state, inventory=(1, 0))
        self.assertIn(Action("throw", (4, 3)), legal_actions(armed, 0, self.config))
        self.assertNotIn(Action("throw", (6, 3)), legal_actions(armed, 0, self.config))
        thrown, _ = step(armed, (Action("throw", (4, 3)), WAIT), self.config)
        self.assertEqual(thrown.inventory, (0, 0))
        capped, _ = step(replace(self.state, inventory=(2, 0)),
                         (Action("shovel", (2, 3)), WAIT), self.config)
        self.assertEqual(capped.inventory[0], 2)

    def test_collision_bounces_both(self):
        state = replace(self.state, positions=((2, 3), (4, 3)))
        bounced, event = step(state, (Action("move", (3, 3)), Action("move", (3, 3))), self.config)
        self.assertTrue(event["collision"])
        self.assertEqual(bounced.positions, state.positions)

    def test_swaps_allowed(self):
        state = replace(self.state, positions=((2, 3), (3, 3)))
        swapped, event = step(state, (Action("move", (3, 3)), Action("move", (2, 3))), self.config)
        self.assertFalse(event["collision"])
        self.assertEqual(swapped.positions, ((3, 3), (2, 3)))

    def test_double_fall_is_draw(self):
        state = replace(self.state, positions=((2, 3), (3, 3)))
        fallen, _ = step(state, (Action("shovel", (3, 3)), Action("shovel", (2, 3))), self.config)
        self.assertEqual(fallen.alive, (False, False))
        self.assertEqual(terminal(fallen, self.config), "double_fall")

    def test_illegal_action_becomes_wait(self):
        result, event = step(self.state, (Action("move", (5, 3)), WAIT), self.config)
        self.assertTrue(event["illegal"][0])
        self.assertEqual(result.positions, self.state.positions)

    def test_timeout_is_draw(self):
        config = Config(max_ticks=1)
        result, _ = step(initial_state(config), (WAIT, WAIT), config)
        self.assertEqual(terminal(result, config), "timeout")
        self.assertEqual(int(result.alive[0]) - int(result.alive[1]), 0)

    def test_replay_is_deterministic_and_policy_actions_legal(self):
        for left in POLICIES:
            for right in POLICIES:
                first = play(left, right, 12345)
                self.assertEqual(first, play(left, right, 12345))
                self.assertFalse(any(any(tick["illegal"]) for tick in first["trace"]))


if __name__ == "__main__":
    unittest.main()
