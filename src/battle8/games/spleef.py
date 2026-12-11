"""11x11 alternating-turn Spleef game environment, public features, and tactical baselines."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import Action, Game, GameState, Policy
from .. import canonical_hash

DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
MAX_IDLE_PLIES = 12


@dataclass(frozen=True)
class SpleefState(GameState):
    size: int = 11
    solid: frozenset[tuple[int, int]] = frozenset()
    positions: tuple[tuple[int, int], tuple[int, int]] = ((2, 5), (8, 5))
    alive: tuple[bool, bool] = (True, True)
    consecutive_waits: int = 0
    max_plies: int = 150
    layout: str = "solid_11"

    def to_dict(self) -> dict[str, Any]:
        return {
            "game": "spleef",
            "size": self.size,
            "layout": self.layout,
            "turn_player": self.turn_player,
            "ply": self.ply,
            "side": self.side,
            "opening_id": self.opening_id,
            "solid": [list(c) for c in sorted(self.solid)],
            "positions": [list(p) for p in self.positions],
            "alive": list(self.alive),
            "consecutive_waits": self.consecutive_waits,
            "max_plies": self.max_plies,
        }


def neighbors(cell: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    x, y = cell
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def component_size(solid: frozenset[tuple[int, int]], start: tuple[int, int], limit: int = 121) -> int:
    if start not in solid:
        return 0
    seen = {start}
    todo = deque([start])
    while todo and len(seen) < limit:
        cur = todo.popleft()
        for nb in neighbors(cur):
            if nb in solid and nb not in seen:
                seen.add(nb)
                todo.append(nb)
    return len(seen)


class SpleefTacticPolicy:
    """Named public tactical baseline policy for Spleef."""

    def __init__(self, tactic: str):
        self.id = f"spleef_{tactic}"
        self.tactic = tactic

    def act(self, state: SpleefState, player: int, game: Game, rng: np.random.Generator) -> Action:
        legal = game.legal_actions(state, player)
        if len(legal) == 1:
            return legal[0]
        here = state.positions[player]
        opp = state.positions[1 - player]
        center = (state.size // 2, state.size // 2)

        # All sensible tactics take an immediate winning break beneath opponent.
        for a in legal:
            if a.kind == "break" and a.value == opp:
                return a

        if self.tactic == "pressure":
            return self._pick(
                legal,
                lambda a: self._score_pressure(state, here, opp, a),
                rng,
            )
        if self.tactic == "cutoff":
            return self._pick(
                legal,
                lambda a: self._score_cutoff(state, here, opp, a),
                rng,
            )
        if self.tactic == "survival":
            return self._pick(
                legal,
                lambda a: self._score_survival(state, here, opp, a),
                rng,
            )
        if self.tactic == "center_control":
            return self._pick(
                legal,
                lambda a: self._score_center(state, here, opp, center, a),
                rng,
            )
        raise ValueError(f"Unknown tactic {self.tactic!r}")

    @staticmethod
    def _pick(actions: list[Action], score_fn, rng: np.random.Generator) -> Action:
        scored = [(score_fn(a), i, a) for i, a in enumerate(actions)]
        best = max(s[0] for s in scored)
        best_actions = [a for val, _, a in scored if val == best]
        return best_actions[int(rng.integers(len(best_actions)))]

    @staticmethod
    def _score_pressure(state: SpleefState, here, opp, a: Action) -> tuple:
        if a.kind == "move":
            safe_deg = sum(n in state.solid for n in neighbors(a.value))
            return (2, -manhattan(a.value, opp), safe_deg)
        if a.kind == "break":
            # Avoid trapping self; prefer breaking near opponent.
            safe_after = sum(n in (state.solid - {a.value}) for n in neighbors(here))
            return (1 if safe_after >= 1 else -2, -manhattan(a.value, opp), safe_after)
        return (-5, 0, 0)

    @staticmethod
    def _score_cutoff(state: SpleefState, here, opp, a: Action) -> tuple:
        if a.kind == "break":
            before = component_size(state.solid, opp)
            solid_after = state.solid - {a.value}
            after = component_size(solid_after, opp)
            self_after = component_size(solid_after, here)
            opp_loss = before - after
            self_safe = 1 if sum(n in solid_after for n in neighbors(here)) >= 1 else 0
            return (3 if opp_loss > 0 else 1, opp_loss if self_safe else -10, self_after, -manhattan(a.value, opp))
        if a.kind == "move":
            comp = component_size(state.solid, a.value)
            return (2, 0, comp, -manhattan(a.value, opp))
        return (-5, 0, 0, 0)

    @staticmethod
    def _score_survival(state: SpleefState, here, opp, a: Action) -> tuple:
        if a.kind == "move":
            comp = component_size(state.solid, a.value)
            deg = sum(n in state.solid for n in neighbors(a.value))
            return (3, comp, deg, manhattan(a.value, opp))
        if a.kind == "break":
            solid_after = state.solid - {a.value}
            comp = component_size(solid_after, here)
            deg = sum(n in solid_after for n in neighbors(here))
            # Prefer breaking near opponent or behind self without cutting own area.
            return (1 if deg >= 2 else -2, comp, deg, -manhattan(a.value, opp))
        return (-5, 0, 0, 0)

    @staticmethod
    def _score_center(state: SpleefState, here, opp, center, a: Action) -> tuple:
        if a.kind == "move":
            comp = component_size(state.solid, a.value)
            return (2, -manhattan(a.value, center), comp, -manhattan(a.value, opp))
        if a.kind == "break":
            solid_after = state.solid - {a.value}
            comp = component_size(solid_after, here)
            opp_comp = component_size(solid_after, opp)
            return (1, comp - opp_comp, -manhattan(a.value, opp), 0)
        return (-5, 0, 0, 0)

    def to_payload(self) -> dict[str, Any]:
        return {"type": "spleef_tactic", "id": self.id, "tactic": self.tactic}

    def policy_hash(self) -> str:
        return canonical_hash(self.to_payload())


class SpleefGame(Game):
    """11x11 alternating-turn Spleef over void."""

    name = "spleef"
    action_feature_dim = 8

    def __init__(self, size: int = 11, max_plies: int = 150, layout: str = "solid_11"):
        if size < 5 or size % 2 != 1:
            raise ValueError("Spleef size must be odd and >= 5")
        self.size = int(size)
        self.max_plies = int(max_plies)
        self.layout = str(layout)

    def opening_pool(self, split: str) -> list[dict[str, Any]]:
        mid = self.size // 2
        if split == "train":
            rows = [mid - 3, mid - 2, mid, mid + 2, mid + 3]
        elif split == "eval":
            rows = [mid - 4, mid - 1, mid, mid + 1, mid + 4]
        else:
            raise ValueError(f"Unknown split: {split!r}")
        return [{"opening_id": f"{split}_r{r}", "row": r} for r in rows if 1 <= r < self.size - 1]

    def initial_state(self, seed: int, side: int = 0, opening: dict[str, Any] | None = None) -> SpleefState:
        if side not in (0, 1):
            raise ValueError("side must be 0 or 1")
        if opening is None:
            pool = self.opening_pool("train")
            opening = pool[abs(int(seed)) % len(pool)]
        row = int(opening["row"])
        solid = {(x, y) for x in range(self.size) for y in range(self.size)}
        if self.layout == "channels_11" and self.size == 11:
            # Symmetric void channels at columns 4 & 6 and rows 4 & 6 with narrow 1-tile bridges.
            # Spawns at x=2 and x=8 are always intact.
            for x in (4, 6):
                for y in range(self.size):
                    if y not in (2, 5, 8):
                        solid.discard((x, y))
            for y in (4, 6):
                for x in (0, 1, 3, 5, 7, 9, 10):
                    solid.discard((x, y))
        elif self.layout != "solid_11":
            raise ValueError(f"Unknown Spleef layout: {self.layout!r}")

        left = (2, row)
        right = (self.size - 3, self.size - 1 - row)
        # player 0 is always learner; side=0 -> learner starts first on left.
        positions = (left, right) if side == 0 else (right, left)
        turn_player = 0 if side == 0 else 1
        return SpleefState(
            turn_player=turn_player,
            ply=0,
            side=side,
            opening_id=str(opening.get("opening_id", f"row_{row}")),
            size=self.size,
            solid=frozenset(solid),
            positions=positions,
            alive=(True, True),
            consecutive_waits=0,
            max_plies=self.max_plies,
            layout=self.layout,
        )

    def legal_actions(self, state: SpleefState, player: int) -> list[Action]:
        if self.terminal(state) is not None or not state.alive[player]:
            return [Action("wait")]
        here = state.positions[player]
        opp = state.positions[1 - player]
        actions: list[Action] = []
        for nb in neighbors(here):
            if nb in state.solid and nb != opp:
                actions.append(Action("move", nb))
        for nb in neighbors(here):
            if nb in state.solid:
                actions.append(Action("break", nb))
        return actions or [Action("wait")]

    def step(self, state: SpleefState, action: Action, player: int | None = None) -> tuple[SpleefState, dict[str, Any]]:
        actor = state.turn_player if player is None else player
        if actor != state.turn_player:
            raise ValueError(f"Not player {actor}'s turn (turn_player={state.turn_player})")
        legal = self.legal_actions(state, actor)
        if action not in legal:
            raise ValueError(f"Illegal Spleef action {action} for player {actor} at {state.positions[actor]}")

        solid = set(state.solid)
        positions = list(state.positions)
        alive = list(state.alive)
        broken_tile = None
        old_pos = positions[actor]

        if action.kind == "wait":
            # Stranded with no legal move or break: floor collapses beneath the player.
            broken_tile = old_pos
            solid.discard(old_pos)
            alive[actor] = False
        elif action.kind == "move":
            # Crumble-on-leave Spleef: moving vacates and removes the departed snow tile.
            positions[actor] = tuple(action.value)
            broken_tile = old_pos
            solid.discard(old_pos)
        elif action.kind == "break":
            broken_tile = tuple(action.value)
            solid.discard(broken_tile)
            for p in (0, 1):
                if positions[p] not in solid:
                    alive[p] = False

        next_state = SpleefState(
            turn_player=1 - actor,
            ply=state.ply + 1,
            side=state.side,
            opening_id=state.opening_id,
            size=state.size,
            solid=frozenset(solid),
            positions=(positions[0], positions[1]),
            alive=(alive[0], alive[1]),
            consecutive_waits=0,
            max_plies=state.max_plies,
            layout=state.layout,
        )
        delta = {
            "broken": list(broken_tile) if broken_tile else None,
            "positions": [list(positions[0]), list(positions[1])],
            "alive": alive,
        }
        return next_state, delta

    def terminal(self, state: SpleefState) -> str | None:
        if not state.alive[0] and not state.alive[1]:
            return "double_fall"
        if not state.alive[0] or not state.alive[1]:
            return "fall"
        if state.consecutive_waits >= MAX_IDLE_PLIES:
            return "idle_draw"
        if state.ply >= state.max_plies:
            return "max_plies"
        return None

    def reward(self, state: SpleefState, player: int) -> float:
        if state.alive[player] and not state.alive[1 - player]:
            return 1.0
        if not state.alive[player] and state.alive[1 - player]:
            return 0.0
        return 0.5

    def observe(self, state: SpleefState, player: int) -> dict[str, Any]:
        return {
            "size": state.size,
            "ply": state.ply,
            "turn_player": state.turn_player,
            "self_pos": list(state.positions[player]),
            "opp_pos": list(state.positions[1 - player]),
            "solid_count": len(state.solid),
            "features": self.public_features(state, player),
        }

    def serialize_state(self, state: SpleefState) -> dict[str, Any]:
        return state.to_dict()

    def deserialize_state(self, payload: dict[str, Any]) -> SpleefState:
        return SpleefState(
            turn_player=int(payload["turn_player"]),
            ply=int(payload["ply"]),
            side=int(payload["side"]),
            opening_id=str(payload.get("opening_id", "default")),
            size=int(payload["size"]),
            solid=frozenset(tuple(c) for c in payload["solid"]),
            positions=(tuple(payload["positions"][0]), tuple(payload["positions"][1])),
            alive=(bool(payload["alive"][0]), bool(payload["alive"][1])),
            consecutive_waits=int(payload.get("consecutive_waits", 0)),
            max_plies=int(payload.get("max_plies", self.max_plies)),
            layout=str(payload.get("layout", self.layout)),
        )

    def public_features(self, state: SpleefState, player: int) -> dict[str, float]:
        here = state.positions[player]
        opp = state.positions[1 - player]
        self_comp = component_size(state.solid, here)
        opp_comp = component_size(state.solid, opp)
        self_deg = sum(n in state.solid and n != opp for n in neighbors(here))
        opp_deg = sum(n in state.solid and n != here for n in neighbors(opp))
        dist = manhattan(here, opp)
        return {
            "self_component": float(self_comp),
            "opp_component": float(opp_comp),
            "component_diff": float(self_comp - opp_comp),
            "self_mobility": float(self_deg),
            "opp_mobility": float(opp_deg),
            "distance": float(dist),
            "solid_fraction": float(len(state.solid)) / float(state.size * state.size),
            "immediate_kill": 1.0 if dist == 1 and opp in state.solid else 0.0,
            "immediate_danger": 1.0 if dist == 1 else 0.0,
        }

    def action_features(self, state: SpleefState, player: int, action: Action) -> np.ndarray:
        here = state.positions[player]
        opp = state.positions[1 - player]
        max_cells = float(state.size * state.size)
        max_dist = float(2 * (state.size - 1))
        center = (state.size // 2, state.size // 2)

        dist_before = manhattan(here, opp)
        opp_comp_before = component_size(state.solid, opp)
        opp_deg_before = sum(n in state.solid for n in neighbors(opp))

        if action.kind == "move":
            nxt = action.value
            solid_after = state.solid - {here}
            self_comp = component_size(solid_after, nxt, limit=60)
            self_deg = sum(n in solid_after and n != opp for n in neighbors(nxt))
            dist_after = manhattan(nxt, opp)
            return np.array(
                [
                    0.0,
                    0.0,
                    self_comp / max_cells,
                    (dist_before - dist_after) / max_dist,
                    self_deg / 4.0,
                    0.0,
                    1.0 - manhattan(nxt, center) / max_dist,
                    1.0 if dist_after == 1 else 0.0,
                ],
                dtype=np.float64,
            )

        if action.kind == "break":
            target = action.value
            kill = 1.0 if target == opp else 0.0
            solid_after = state.solid - {target}
            self_comp = component_size(solid_after, here, limit=60)
            opp_comp_after = 0 if kill else component_size(solid_after, opp, limit=60)
            opp_deg_after = sum(n in solid_after for n in neighbors(opp))
            self_deg = sum(n in solid_after and n != opp for n in neighbors(here))
            return np.array(
                [
                    kill,
                    (opp_comp_before - opp_comp_after) / max_cells,
                    self_comp / max_cells,
                    0.0,
                    self_deg / 4.0,
                    (opp_deg_before - opp_deg_after) / 4.0,
                    1.0 - manhattan(target, center) / max_dist,
                    0.0,
                ],
                dtype=np.float64,
            )

        # wait (stranded collapse)
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    def public_tactics(self) -> dict[str, Policy]:
        return {
            "pressure": SpleefTacticPolicy("pressure"),
            "cutoff": SpleefTacticPolicy("cutoff"),
            "survival": SpleefTacticPolicy("survival"),
            "center_control": SpleefTacticPolicy("center_control"),
        }
